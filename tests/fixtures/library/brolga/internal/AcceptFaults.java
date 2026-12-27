package brolga.internal;

import java.io.File;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketException;

/** Faults called only by test-built socket classes; the JVM uses an application resource model. */
public class AcceptFaults {
    private static boolean active;
    private static boolean fired;
    private static int phase;
    private static int cleanupMode;
    private static int addresses;
    private static int closes;
    private static Throwable primary;
    private static Throwable cleanup;

    public static void address() {
        if (!active) return;
        addresses++;
        if (phase == 0 || phase == 2 && addresses == 2) {
            fired = true;
            if (phase == 2) throw (AssertionError) primary;
            throw (IllegalStateException) primary;
        }
    }

    public static void localName() throws SocketException {
        if (active && phase == 1) {
            fired = true;
            throw (SocketException) primary;
        }
    }

    public static void closed() throws SocketException {
        if (!active) return;
        closes++;
        if (fired && cleanupMode == 1) throw (SocketException) cleanup;
        if (fired && cleanupMode == 2) throw (AssertionError) cleanup;
    }

    private static final class Accepted implements AutoCloseable {
        final Socket socket;
        Accepted(Socket socket) { this.socket = socket; }
        @Override public void close() throws Exception {
            socket.close();
            // The real JVM's Socket does not call the test hook.
            if (closes == 0) closed();
        }
    }

    private static int descriptors() {
        String[] names = new File("/dev/fd").list();
        if (names == null) throw new AssertionError("cannot list /dev/fd");
        return names.length;
    }

    private static void modelFailure() throws SocketException {
        if (phase >= 0 && !Boolean.getBoolean("accept.oracle")) {
            throw new AssertionError("constructor fault did not fire before accept returned");
        }
        if (phase == 0) address();
        if (phase == 1) localName();
        if (phase == 2) {
            address();
            address();
        }
    }

    private static void attempt(int where, int closing, boolean print) throws Exception {
        InetAddress loop = InetAddress.getLoopbackAddress();
        try (ServerSocket listener = new ServerSocket(0, 50, loop);
                Socket client = new Socket(loop, listener.getLocalPort())) {
            int before = descriptors();
            phase = where;
            cleanupMode = closing;
            addresses = 0;
            closes = 0;
            fired = false;
            primary = where == 1 ? new SocketException("local-name failure")
                    : where == 2 ? new AssertionError("local address conversion failure")
                    : new IllegalStateException("remote address conversion failure");
            cleanup = closing == 2 ? new AssertionError("cleanup failure")
                    : new SocketException("cleanup failure");
            Throwable caught = null;
            active = true;
            try {
                Socket accepted = listener.accept();
                try (Accepted resource = new Accepted(accepted)) {
                    modelFailure();
                }
            } catch (Throwable failed) {
                caught = failed;
            } finally {
                active = false;
            }
            if (where >= 0) {
                if (caught != primary) throw new AssertionError("first failure lost", caught);
                Throwable[] suppressed = caught.getSuppressed();
                int expected = closing == 0 ? 0 : 1;
                if (suppressed.length != expected
                        || expected == 1 && suppressed[0] != cleanup) {
                    throw new AssertionError("cleanup failure lost");
                }
            } else if (caught != null) {
                throw new AssertionError("ordinary accept failed", caught);
            }
            if (closes != 1) throw new AssertionError("native closes: " + closes);
            if (print && descriptors() != before) throw new AssertionError("accepted descriptor leaked");
            if (print) System.out.println("phase " + where + ", cleanup " + closing
                    + ": closed once, first failure kept, descriptors unchanged");
        }
    }

    public static void main(String[] args) throws Exception {
        if (args.length != 0) System.setProperty("java.net.preferIPv4Stack", "true");
        System.out.println("accept ownership");
        for (int where = -1; where < 3; where++) {
            for (int closing = 0; closing < 3; closing++) attempt(where, closing, false);
        }
        for (int round = 0; round < 3; round++) {
            for (int where = -1; where < 3; where++) {
                for (int closing = 0; closing < 3; closing++) attempt(where, closing, true);
            }
        }
    }
}

/** The same ownership checks on a scheduler socket path. */
class AcceptFaultThreads {
    public static void main(String[] args) throws Exception {
        Throwable[] failed = new Throwable[1];
        Thread task = Thread.ofVirtual().start(() -> {
            try { AcceptFaults.main(args); } catch (Throwable failure) { failed[0] = failure; }
        });
        task.join();
        if (failed[0] != null) throw new AssertionError(failed[0]);
    }
}
