import java.io.IOException;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.util.ArrayList;
import java.util.List;

/**
 * What the JVM does at the limits of a system's sockets, where macOS and Linux differ: the sizes
 * of buffers, linger times, a connect to port 0 and one to a listener whose queue is full.
 *
 * <p>Run it with {@code java tests/probes/SocketLimitsProbe.java}. To see a connect with no local
 * port left on Linux, narrow {@code net.ipv4.ip_local_port_range} and connect until it fails.
 */
public class SocketLimitsProbe {
    static final InetAddress LOOP = InetAddress.getLoopbackAddress();

    interface Action {
        Object run() throws IOException;
    }

    static void show(String what, Action action) {
        String result;
        try {
            result = String.valueOf(action.run());
        } catch (IOException failed) {
            result = failed.toString();
        }
        System.out.println(what + ": " + result);
    }

    static void buffers() {
        for (int size : new int[] {1, 1023, 1024, 1025, 6_710_884, 6_710_885, 1 << 30, Integer.MAX_VALUE}) {
            show("buffers of " + size, () -> {
                try (Socket socket = new Socket()) {
                    socket.setSendBufferSize(size);
                    socket.setReceiveBufferSize(size);
                    return "send " + socket.getSendBufferSize() + " receive " + socket.getReceiveBufferSize();
                }
            });
        }
    }

    static void linger() {
        for (int time : new int[] {1, 327, 328, 32_767, 32_768, 65_535, 65_536}) {
            show("linger " + time, () -> {
                try (Socket socket = new Socket()) {
                    socket.setSoLinger(true, time);
                    return socket.getSoLinger();
                }
            });
        }
    }

    /** How long a close waits for a peer that reads nothing. */
    static void lingeringClose(int time) {
        show("close with linger " + time, () -> {
            try (ServerSocket server = new ServerSocket(0, 50, LOOP)) {
                Socket near = new Socket(LOOP, server.getLocalPort());
                Socket far = server.accept();
                near.setSoLinger(true, time);
                Thread writer = Thread.ofPlatform().daemon().start(() -> {
                    try {
                        near.getOutputStream().write(new byte[32 << 20]);
                    } catch (IOException closed) {
                        // The close ends it.
                    }
                });
                try {
                    writer.join(300);
                } catch (InterruptedException unexpected) {
                    throw new IOException(unexpected);
                }
                long start = System.nanoTime();
                near.close();
                long tenths = Math.round((System.nanoTime() - start) / 1e8);
                far.close();
                return tenths / 10.0 + " s";
            }
        });
    }

    static void connects(int limit) {
        show("connect to port 0, limit " + limit, () -> {
            try (Socket socket = new Socket()) {
                socket.connect(new InetSocketAddress(LOOP, 0), limit);
                return "connected";
            }
        });
        List<Socket> queued = new ArrayList<>();
        try (ServerSocket server = new ServerSocket(0, 1, LOOP)) {
            show("connect to a full queue, limit " + limit, () -> {
                while (true) {
                    Socket next = new Socket();
                    next.connect(new InetSocketAddress(LOOP, server.getLocalPort()), limit);
                    queued.add(next);
                }
            });
            for (Socket socket : queued) {
                socket.close();
            }
        } catch (IOException unexpected) {
            throw new AssertionError(unexpected);
        }
    }

    public static void main(String[] args) throws InterruptedException {
        buffers();
        linger();
        lingeringClose(2);
        lingeringClose(200);
        connects(300);
        Thread.ofVirtual().start(() -> connects(0)).join();
    }
}
