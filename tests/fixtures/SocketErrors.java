import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketAddress;

/**
 * What a socket program is told when a call cannot be made or fails, in a program with no
 * threads. Every time limit here passes with nothing on the way, and nothing waits for a chosen
 * time.
 */
public class SocketErrors {
    interface Body {
        Object run() throws Exception;
    }

    static final class OtherAddress extends SocketAddress {}

    static void show(String label, Body body) {
        String result;
        try {
            result = String.valueOf(body.run());
        } catch (NullPointerException failed) {
            // The JVM's description of a null is not the library's message.
            result = "!" + failed.getClass().getName();
        } catch (Exception failed) {
            result = "!" + failed.getClass().getName() + ": " + failed.getMessage();
        }
        System.out.println(label + " = " + result);
    }

    static Body done(Action action) {
        return () -> {
            action.run();
            return "done";
        };
    }

    interface Action {
        void run() throws Exception;
    }

    static void arguments(InetAddress loop) {
        show("server port -1", () -> new ServerSocket(-1));
        show("server port 65536", () -> new ServerSocket(65536, 1, loop));
        show("socket null", () -> new Socket((InetAddress) null, 1));
        show("socket port -1", () -> new Socket(loop, -1));
        show("socket port 65536", () -> new Socket(loop, 65536));
        show("socket local port", () -> new Socket(loop, 1, loop, -1));
        show("socket port 0", () -> new Socket(loop, 0));
        show("connect null", done(() -> new Socket().connect(null)));
        show("connect null -1", done(() -> new Socket().connect(null, -1)));
        show("connect other", done(() -> new Socket().connect(new OtherAddress())));
        show("bind other", done(() -> new Socket().bind(new OtherAddress())));
        show("server bind other", done(() -> new ServerSocket().bind(new OtherAddress())));
        show("bind unresolved", done(() ->
                new Socket().bind(InetSocketAddress.createUnresolved("h", 1))));
        show("server bind unresolved", done(() ->
                new ServerSocket().bind(InetSocketAddress.createUnresolved("h", 1))));
        Socket timed = new Socket();
        show("connect -1", done(() -> timed.connect(new InetSocketAddress(loop, 1), -1)));
        System.out.println("still open " + !timed.isClosed());
        show("so timeout -1", done(() -> timed.setSoTimeout(-1)));
        show("linger on -1", done(() -> timed.setSoLinger(true, -1)));
        show("linger off -1", done(() -> timed.setSoLinger(false, -1)));
        show("streams unconnected", () -> timed.getInputStream());
        show("out unconnected", () -> timed.getOutputStream());
        show("server so timeout -1", done(() -> new ServerSocket().setSoTimeout(-1)));
        show("accept unbound", () -> new ServerSocket().accept());
        Socket unresolved = new Socket();
        show("connect unresolved",
                done(() -> unresolved.connect(InetSocketAddress.createUnresolved("h", 1))));
        System.out.println("closed " + unresolved.isClosed() + " bound " + unresolved.isBound());
        show("after unresolved",
                done(() -> unresolved.connect(new InetSocketAddress(loop, 1))));
    }

    static void states(InetAddress loop) throws IOException {
        ServerSocket server = new ServerSocket(0, 50, loop);
        int port = server.getLocalPort();
        show("port in use", () -> new ServerSocket(port, 50, loop));
        ServerSocket second = new ServerSocket();
        show("bind in use", done(() -> second.bind(new InetSocketAddress(loop, port))));
        System.out.println("open unbound " + !second.isClosed() + " " + !second.isBound());
        show("not local", done(() ->
                second.bind(new InetSocketAddress(InetAddress.ofLiteral("192.0.2.1"), 0))));
        show("then bind", done(() -> second.bind(new InetSocketAddress(loop, 0))));
        show("bind twice", done(() -> second.bind(new InetSocketAddress(loop, 0))));
        second.close();
        show("client bind in use", done(() ->
                new Socket().bind(new InetSocketAddress(loop, port))));

        Socket client = new Socket(loop, port);
        Socket accepted = server.accept();
        show("connect twice", done(() -> client.connect(new InetSocketAddress(loop, port))));
        show("bind connected", done(() -> client.bind(new InetSocketAddress(loop, 0))));
        Socket bound = new Socket();
        bound.bind(null);
        show("bound twice", done(() -> bound.bind(null)));
        System.out.println(bound);
        bound.close();

        InputStream in = client.getInputStream();
        OutputStream out = client.getOutputStream();
        client.setSoTimeout(20);
        System.out.println("so timeout " + client.getSoTimeout());
        show("read timed", () -> in.read());
        show("read timed again", () -> in.read(new byte[4]));
        accepted.getOutputStream().write(9);
        show("read after timeouts", () -> in.read());
        server.setSoTimeout(20);
        show("accept timed", () -> server.accept());
        show("read null", () -> in.read(null, 0, 1));
        show("read range", () -> in.read(new byte[2], 1, 2));
        show("read nothing", () -> in.read(new byte[2], 2, 0));
        show("write null", done(() -> out.write(null, 0, 1)));
        show("write range", done(() -> out.write(new byte[2], -1, 1)));

        client.close();
        show("closed read", () -> in.read());
        show("closed read nothing", () -> in.read(new byte[1], 0, 0));
        show("closed available", () -> in.available());
        show("closed write", done(() -> out.write(1)));
        show("closed write nothing", done(() -> out.write(new byte[0])));
        show("closed flush", done(() -> out.flush()));
        show("closed in", () -> client.getInputStream());
        show("closed out", () -> client.getOutputStream());
        show("closed connect", done(() -> client.connect(new InetSocketAddress(loop, port))));
        show("closed bind", done(() -> client.bind(null)));
        show("closed so timeout", () -> client.getSoTimeout());
        show("closed set so timeout", done(() -> client.setSoTimeout(1)));
        show("closed linger", () -> client.getSoLinger());
        show("closed set linger", done(() -> client.setSoLinger(true, 1)));
        show("closed no delay", () -> client.getTcpNoDelay());
        show("closed keep alive", () -> client.getKeepAlive());
        show("closed reuse", () -> client.getReuseAddress());
        accepted.close();

        server.close();
        show("closed accept", () -> server.accept());
        show("closed server bind", done(() -> server.bind(null)));
        show("closed server timeout", () -> server.getSoTimeout());
        show("closed server set timeout", done(() -> server.setSoTimeout(1)));
        show("closed server reuse", () -> server.getReuseAddress());
        show("refused", () -> new Socket(loop, port));
        Socket refused = new Socket();
        show("refused connect", done(() -> refused.connect(new InetSocketAddress(loop, port))));
        System.out.println("closed " + refused.isClosed() + " connected " + refused.isConnected());
        show("after refused",
                done(() -> refused.connect(new InetSocketAddress(loop, port))));

        ServerSocket never = new ServerSocket();
        never.close();
        System.out.println(never + " " + never.isBound() + " " + never.getLocalPort());
    }

    /** macOS delivers the other end's reset a moment later, even over loopback. */
    static void letAnswerArrive() throws IOException {
        try {
            Thread.sleep(100);
        } catch (InterruptedException unexpected) {
            throw new IOException(unexpected);
        }
    }

    /** The other end resets the connection, which a close with no linger does. */
    static void broken(InetAddress loop) throws IOException {
        try (ServerSocket server = new ServerSocket(0, 50, loop)) {
            for (boolean writeFirst : new boolean[] {false, true}) {
                Socket client = new Socket(loop, server.getLocalPort());
                Socket peer = server.accept();
                InputStream in = client.getInputStream();
                OutputStream out = client.getOutputStream();
                peer.getOutputStream().write(5);
                System.out.println("buffered " + in.read());
                peer.setSoLinger(true, 0);
                peer.close();
                if (writeFirst) {
                    letAnswerArrive();
                    show("reset write", done(() -> out.write(1)));
                    show("reset write again", done(() -> out.write(1)));
                    show("then read", () -> in.read());
                } else {
                    show("reset read", () -> in.read());
                    show("reset read again", () -> in.read());
                    show("then available", () -> in.available());
                    show("then write", done(() -> out.write(1)));
                }
                client.close();
            }

            Socket client = new Socket(loop, server.getLocalPort());
            Socket peer = server.accept();
            peer.close();
            OutputStream out = client.getOutputStream();
            show("gone read", () -> client.getInputStream().read());
            show("gone write", done(() -> out.write(1)));
            letAnswerArrive();
            show("gone write 2", done(() -> out.write(1)));
            show("gone write 3", done(() -> out.write(1)));
            show("gone read again", () -> client.getInputStream().read());
            client.close();
        }
    }

    /** A plain close of a socket with input that was never read still ends its stream cleanly. */
    static void unread(InetAddress loop) throws IOException {
        try (ServerSocket server = new ServerSocket(0, 50, loop);
                Socket client = new Socket(loop, server.getLocalPort())) {
            Socket peer = server.accept();
            client.getOutputStream().write(new byte[] {1, 2, 3});
            while (peer.getInputStream().available() < 3) {
                Thread.yield();
            }
            peer.close();
            show("closed with input unread", () -> client.getInputStream().read());
            show("and again", () -> client.getInputStream().read());
        }
    }

    public static void main(String[] args) throws IOException {
        InetAddress loop = InetAddress.getLoopbackAddress();
        arguments(loop);
        states(loop);
        broken(loop);
        unread(loop);
        try (ServerSocket anywhere = new ServerSocket(0)) {
            System.out.println("reuse " + anywhere.getReuseAddress() + " " + anywhere.getInetAddress());
        }
    }
}
