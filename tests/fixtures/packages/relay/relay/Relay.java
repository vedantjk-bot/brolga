package relay;

import java.io.IOException;
import java.io.InputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketException;
import java.net.SocketTimeoutException;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * One thread, one client connection at a time. Arguments: upstream port, file for the listening
 * port, then {@code --idle MS}, {@code --wait MS}, {@code --backlog N}, {@code --log}.
 */
public final class Relay {
    private static final int BODY_LIMIT = 1 << 20;
    private static final int UPSTREAM_LIMIT = 32 << 20;
    private static final int DRAIN_LIMIT = 4 << 20;

    private final InetSocketAddress upstreamAt;
    private int idle = 30_000;
    private int wait = 10_000;
    private int backlog = 1024;
    private boolean log;
    private boolean quit;

    private Socket upstream;
    private HttpReader replies;
    private final byte[] chunk = new byte[16384];

    private Relay(int upstreamPort) {
        upstreamAt = new InetSocketAddress(InetAddress.getLoopbackAddress(), upstreamPort);
    }

    public static void main(String[] args) throws IOException {
        Relay relay = new Relay(Integer.parseInt(args[0]));
        for (int i = 2; i < args.length; i++) {
            switch (args[i]) {
                case "--idle" -> relay.idle = Integer.parseInt(args[++i]);
                case "--wait" -> relay.wait = Integer.parseInt(args[++i]);
                case "--backlog" -> relay.backlog = Integer.parseInt(args[++i]);
                case "--log" -> relay.log = true;
                default -> throw new IllegalArgumentException(args[i]);
            }
        }
        relay.run(Path.of(args[1]));
    }

    private void run(Path portFile) throws IOException {
        try (ServerSocket server =
                new ServerSocket(0, backlog, InetAddress.getLoopbackAddress())) {
            Files.writeString(portFile, server.getLocalPort() + "\n");
            while (!quit) {
                try (Socket client = server.accept()) {
                    serve(client);
                } catch (IOException gone) {
                    log("client gone");
                }
            }
        }
        dropUpstream();
    }

    private void log(String line) {
        if (log) {
            System.out.println(line);
        }
    }

    private void serve(Socket client) throws IOException {
        client.setSoTimeout(idle);
        client.setTcpNoDelay(true);
        InputStream in = client.getInputStream();
        HttpReader requests = new HttpReader(false, BODY_LIMIT);
        while (true) {
            Message request;
            try {
                request = requests.next();
            } catch (HttpError bad) {
                refuse(client, bad.status);
                return;
            }
            if (request == null) {
                int got;
                try {
                    got = in.read(chunk);
                } catch (SocketTimeoutException silent) {
                    if (requests.started()) {
                        refuse(client, 408);
                    } else {
                        log("idle");
                    }
                    return;
                } catch (SocketException left) {
                    // The answer went to a client that had left. On macOS the read after it then
                    // finds the end or a reset, whichever is there first, also on the JVM.
                    if (requests.started()) {
                        throw left;
                    }
                    return;
                }
                if (got < 0) {
                    if (requests.started()) {
                        log("client left mid request");
                    }
                    return;
                }
                requests.add(chunk, 0, got);
                continue;
            }
            Handling.Reply reply = answer(request);
            log(request.first + " " + request.second + " " + reply.status());
            client.getOutputStream().write(reply.bytes());
            if (reply.close()) {
                finish(client);
                return;
            }
        }
    }

    private void refuse(Socket client, int status) throws IOException {
        log("refused " + status);
        client.getOutputStream().write(Handling.error(status, true).bytes());
        finish(client);
    }

    /** Reads off what the client still sends, so that closing does not reset the answer away. */
    private void finish(Socket client) throws IOException {
        client.shutdownOutput();
        client.setSoTimeout(500);
        InputStream in = client.getInputStream();
        int drained = 0;
        try {
            int got;
            while (drained < DRAIN_LIMIT && (got = in.read(chunk)) >= 0) {
                drained += got;
            }
        } catch (IOException ignored) {
            // The answer is sent; how the connection ends changes nothing.
        }
    }

    private Handling.Reply answer(Message request) {
        boolean close = !request.keepAlive(request.third);
        try {
            if (request.first.equals("POST") && request.second.equals("/quit")) {
                quit = true;
                return Handling.error(200, true);
            }
            byte[] out = Handling.upstreamRequest(request);
            return Handling.reply(request, call(out, request.first.equals("GET")));
        } catch (HttpError failed) {
            return Handling.error(failed.status, close);
        }
    }

    /** Sends a request upstream and returns its reply. */
    private Message call(byte[] request, boolean repeatable) throws HttpError {
        while (true) {
            boolean reused = upstream != null;
            boolean heard = false;
            try {
                if (!reused) {
                    connect();
                }
                upstream.getOutputStream().write(request);
                InputStream in = upstream.getInputStream();
                while (true) {
                    Message reply = replies.next();
                    if (reply == null) {
                        int got = in.read(chunk);
                        if (got >= 0) {
                            heard = true;
                            replies.add(chunk, 0, got);
                            continue;
                        }
                        reply = replies.end();
                        if (reply == null) {
                            break;
                        }
                        dropUpstream();
                        return reply;
                    }
                    if (!reply.keepAlive(reply.first) || replies.started()) {
                        dropUpstream();
                    }
                    return reply;
                }
            } catch (SocketTimeoutException silent) {
                dropUpstream();
                throw new HttpError(504);
            } catch (HttpError bad) {
                dropUpstream();
                throw new HttpError(502);
            } catch (IOException failed) {
                // Handled below, as the end of the stream is.
            }
            dropUpstream();
            // A connection kept from before may have been closed since: try a new one, once.
            if (!reused || heard || !repeatable) {
                throw new HttpError(502);
            }
        }
    }

    private void connect() throws IOException {
        Socket socket = new Socket();
        socket.connect(upstreamAt, wait);
        socket.setSoTimeout(wait);
        socket.setTcpNoDelay(true);
        upstream = socket;
        replies = new HttpReader(true, UPSTREAM_LIMIT);
    }

    private void dropUpstream() {
        if (upstream != null) {
            try {
                upstream.close();
            } catch (IOException ignored) {
                // Nothing is left to do with it.
            }
            upstream = null;
        }
    }
}
