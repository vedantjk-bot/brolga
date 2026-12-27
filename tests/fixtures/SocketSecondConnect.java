import java.io.FileInputStream;
import java.io.IOException;
import java.net.*;
import java.util.ArrayList;
import java.util.List;

/** A connect known to have reached Linux's SYN_SENT state, followed by another on that socket. */
public class SocketSecondConnect {
    static final InetAddress LOOP = InetAddress.getLoopbackAddress();
    interface Action { Object run() throws Exception; }
    static final class Call {
        final Thread thread;
        String result;

        Call(boolean virtual, Action action) {
            Runnable body = () -> {
                try {
                    result = String.valueOf(action.run());
                } catch (Exception failed) {
                    result = "!" + failed.getClass().getName() + ": " + failed.getMessage();
                }
                result += " status " + Thread.currentThread().isInterrupted();
            };
            thread = virtual ? Thread.ofVirtual().start(body) : Thread.ofPlatform().start(body);
        }

        /** Gives the thread turns enough to reach its wait. */
        Call begun() {
            for (int i = 0; i < 100; i++) {
                Thread.yield();
            }
            return this;
        }

        /** Returns once the virtual thread waits, or has ended when it should not have. */
        Call waiting() {
            while (thread.getState() != Thread.State.WAITING
                    && thread.getState() != Thread.State.TIMED_WAITING
                    && thread.getState() != Thread.State.TERMINATED) {
                Thread.yield();
            }
            return this;
        }

        String join() throws InterruptedException {
            thread.join();
            return result;
        }
    }

    /**
     * Returns once a connection to the port is on its way and has no answer, which Linux lists as
     * `SYN_SENT` (02). A thread's state also shows a wait that comes before the connect.
     */
    static void onItsWay(int port) throws IOException {
        String unanswered = ":" + Integer.toHexString(port).toUpperCase() + " 02 ";
        boolean seen = false;
        while (!seen) {
            Thread.yield();
            for (String table : new String[] {"/proc/net/tcp", "/proc/net/tcp6"}) {
                try (FileInputStream in = new FileInputStream(table)) {
                    seen |= new String(in.readAllBytes()).contains(unanswered);
                }
            }
        }
    }

    /** A second connect of a socket waits for the first, and then fails as it must. */
    static void secondConnect() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 1, LOOP)) {
            InetSocketAddress at = new InetSocketAddress(LOOP, server.getLocalPort());
            List<Socket> queued = new ArrayList<>();
            while (queued.size() < 20) {
                Socket next = new Socket();
                try {
                    next.connect(at, 200);
                    queued.add(next);
                } catch (SocketTimeoutException full) {
                    break;
                }
            }
            Socket socket = new Socket();
            Call first = new Call(true, () -> {
                socket.connect(at);
                return "connected";
            });
            onItsWay(at.getPort());
            first.waiting();
            // The first is answered about a second after it was made, so a limit that ran behind it
            // would end this one. The JVM sometimes ends it for a limit of a millisecond.
            Call second = new Call(true, () -> {
                socket.connect(at, 200);
                return "connected";
            }).waiting();
            System.out.println("second connect " + second.thread.getState() + " " + socket);
            try {
                socket.bind(null);
            } catch (SocketException refused) {
                System.out.println("bind meanwhile: " + refused.getClass().getName() + ": "
                        + refused.getMessage() + " closed " + socket.isClosed());
            }
            second.thread.interrupt();
            // A socket that is closed by now never arrives, and must not be waited for.
            int coming = queued.size() + (socket.isClosed() ? 0 : 1);
            for (int i = 0; i < coming; i++) {
                server.accept().close();
            }
            System.out.println("first: " + first.join());
            System.out.println("second: " + second.join() + " closed " + socket.isClosed()
                    + " connected " + socket.isConnected());
            for (Socket other : queued) {
                other.close();
            }
        }
    }

    public static void main(String[] args) throws Exception { secondConnect(); }
}
