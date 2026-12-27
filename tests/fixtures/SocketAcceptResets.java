import java.io.IOException;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketTimeoutException;

/** Reset clients leave the listener usable, with and without a time limit. */
public class SocketAcceptResets {
    static void reset(InetAddress loop, int port) throws IOException {
        try (Socket peer = new Socket(loop, port)) {
            peer.setSoLinger(true, 0);
        }
        // macOS delivers the reset a moment later, even over loopback, and accept must come after it.
        try {
            Thread.sleep(100);
        } catch (InterruptedException unexpected) {
            throw new IOException(unexpected);
        }
    }

    static void run(String[] args) throws Exception {
        if (args.length != 0) System.setProperty("java.net.preferIPv4Stack", "true");
        InetAddress loop = InetAddress.getLoopbackAddress();
        for (boolean timed : new boolean[] {false, true}) {
            try (ServerSocket server = new ServerSocket(0, 50, loop)) {
                reset(loop, server.getLocalPort());
                if (timed) {
                    server.setSoTimeout(80);
                    boolean expired = false;
                    for (int n = 0; n < 32 && !expired; n++) {
                        Socket peer;
                        try {
                            peer = server.accept();
                        } catch (SocketTimeoutException timeout) {
                            expired = true;
                            break;
                        }
                        try (peer) {
                            peer.setSoTimeout(200);
                            try { peer.getInputStream().read(); } catch (IOException reset) { }
                        }
                    }
                    System.out.println("empty after reset: " + expired);
                    if (!expired) throw new AssertionError("reset connections did not drain");
                }
                try (Socket good = new Socket(loop, server.getLocalPort())) {
                    good.getOutputStream().write(42);
                    boolean received = false;
                    for (int n = 0; n < 32 && !received; n++) {
                        try (Socket peer = server.accept()) {
                            peer.setSoTimeout(200);
                            try { received = peer.getInputStream().read() == 42; }
                            catch (IOException reset) { }
                        }
                    }
                    System.out.println("timed " + timed + ", ordinary peer: " + received);
                    if (!received) throw new AssertionError("ordinary connection was lost");
                }
            }
        }
    }

    public static void main(String[] args) throws Exception { run(args); }
}

/** A separate entry point makes the same cases use the scheduler's socket paths. */
class SocketAcceptResetThreads {
    public static void main(String[] args) throws Exception {
        Throwable[] failure = new Throwable[1];
        Thread task = Thread.ofVirtual().start(() -> {
            try { SocketAcceptResets.run(args); }
            catch (Throwable failed) { failure[0] = failed; }
        });
        task.join();
        if (failure[0] != null) throw new AssertionError(failure[0]);
    }
}
