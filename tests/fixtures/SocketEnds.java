import java.io.File;
import java.io.FileInputStream;
import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.SocketException;
import java.net.SocketTimeoutException;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * The ways a socket call that waits can end other than by what it waits for: a close by another
 * thread, an interrupt, a time limit and the end of the program.
 *
 * <p>Nothing tells when a platform thread has begun to wait in a socket call, so what is printed
 * about one does not depend on whether it had. A virtual thread's state does tell.
 */
public class SocketEnds {
    static final InetAddress LOOP = InetAddress.getLoopbackAddress();

    /**
     * Whether a connection waits when the listener's queue is full. macOS resets it at once, and
     * has no `/proc`, which {@link #onItsWay} reads.
     */
    static final boolean FULL_QUEUE_WAITS = new File("/proc/net/tcp").exists();

    interface Action {
        Object run() throws Exception;
    }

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

    /** A connection whose writes block once the buffers are full, for nothing reads them. */
    static final byte[] MORE_THAN_FITS = new byte[32 << 20];

    static void closedByAnother(boolean virtual) throws Exception {
        ServerSocket server = new ServerSocket(0, 50, LOOP);
        Call accept = new Call(virtual, () -> {
            try {
                return server.accept();
            } catch (SocketException closed) {
                // "Socket closed" from the wait, "Socket is closed" if it had not begun.
                return "closed";
            }
        }).begun();
        server.close();
        System.out.println("accept: " + accept.join());

        try (ServerSocket other = new ServerSocket(0, 50, LOOP)) {
            Socket client = new Socket(LOOP, other.getLocalPort());
            Socket peer = other.accept();
            InputStream in = client.getInputStream();
            OutputStream out = client.getOutputStream();
            Call read = new Call(virtual, () -> in.read()).begun();
            Call second = new Call(virtual, () -> in.read()).begun();
            Call write = new Call(virtual, () -> {
                out.write(MORE_THAN_FITS);
                return "wrote";
            }).begun();
            client.close();
            System.out.println("read: " + read.join());
            System.out.println("second read: " + second.join());
            System.out.println("write: " + write.join());
            peer.close();
        }
    }

    /**
     * A reader whose bytes are always there is closed between two of its reads, and another
     * connection takes the closed one's place. The reader never sees that connection's bytes.
     */
    static void closedBetweenReads() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 50, LOOP);
                ServerSocket next = new ServerSocket(0, 50, LOOP)) {
            for (int round = 0; round < 5; round++) {
                Socket client = new Socket(LOOP, server.getLocalPort());
                Socket peer = server.accept();
                InputStream in = client.getInputStream();
                Call writer = new Call(false, () -> {
                    byte[] ones = new byte[1 << 16];
                    java.util.Arrays.fill(ones, (byte) 1);
                    try {
                        while (true) {
                            peer.getOutputStream().write(ones);
                        }
                    } catch (SocketException closed) {
                        return "closed";
                    }
                });
                AtomicInteger reads = new AtomicInteger();
                Call reader = new Call(false, () -> {
                    try {
                        while (true) {
                            int b = in.read();
                            if (b != 1) {
                                return "read " + b;
                            }
                            reads.incrementAndGet();
                        }
                    } catch (SocketException closed) {
                        return closed.getMessage();
                    }
                });
                while (reads.get() < 1000) {
                    Thread.yield();
                }
                client.close();
                try (Socket other = new Socket(LOOP, next.getLocalPort());
                        Socket feeding = next.accept()) {
                    byte[] twos = new byte[1000];
                    java.util.Arrays.fill(twos, (byte) 2);
                    feeding.getOutputStream().write(twos);
                    System.out.println("between reads: " + reader.join());
                }
                peer.close();
                writer.join();
            }
        }
    }

    /**
     * A call behind another of its kind waits for its turn. Its time limit runs, an interrupt
     * does not end it, and its thread is waiting also when it is a platform thread.
     */
    static void behindAnother() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 50, LOOP)) {
            for (boolean virtual : new boolean[] {false, true}) {
                Socket client = new Socket(LOOP, server.getLocalPort());
                Socket peer = server.accept();
                InputStream in = client.getInputStream();
                Call one = new Call(virtual, () -> in.read());
                Call two = new Call(virtual, () -> in.read());
                // Which of two platform threads is ahead is not given; one of them is behind.
                Thread.State first;
                Thread.State second;
                do {
                    Thread.yield();
                    first = one.thread.getState();
                    second = two.thread.getState();
                } while (first != Thread.State.WAITING && second != Thread.State.WAITING);
                if (virtual) {
                    one.waiting();
                    two.waiting();
                    System.out.println("virtual readers " + one.thread.getState() + " "
                            + two.thread.getState());
                }
                client.close();
                System.out.println("both: " + one.join() + " | " + two.join());
                peer.close();
            }

            Socket client = new Socket(LOOP, server.getLocalPort());
            Socket peer = server.accept();
            InputStream in = client.getInputStream();
            Call head = new Call(true, () -> in.read()).waiting();
            client.setSoTimeout(20);
            Call limited = new Call(true, () -> in.read());
            System.out.println("limited behind: " + limited.join() + " closed " + client.isClosed());
            client.setSoTimeout(600_000);
            Call behind = new Call(true, () -> in.read()).waiting();
            System.out.println("behind " + behind.thread.getState());
            behind.thread.interrupt();
            peer.getOutputStream().write(new byte[] {'y', 'z'});
            System.out.println("head: " + head.join() + " behind: " + behind.join() + " closed "
                    + client.isClosed());

            client.setSoTimeout(0);
            head = new Call(true, () -> in.read()).waiting();
            behind = new Call(true, () -> in.read()).waiting();
            behind.thread.interrupt();
            peer.getOutputStream().write('y');
            System.out.println("head: " + head.join() + " behind with nothing: " + behind.join()
                    + " closed " + client.isClosed());
            peer.close();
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

    static void platformInterrupt() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 50, LOOP)) {
            Socket[] accepted = new Socket[1];
            Call accept = new Call(false, () -> {
                accepted[0] = server.accept();
                return "accepted";
            }).begun();
            accept.thread.interrupt();
            Socket client = new Socket(LOOP, server.getLocalPort());
            System.out.println("platform accept: " + accept.join());

            Call read = new Call(false, () -> accepted[0].getInputStream().read()).begun();
            read.thread.interrupt();
            read.begun();
            client.getOutputStream().write(17);
            System.out.println("platform read: " + read.join());

            Thread.currentThread().interrupt();
            client.getOutputStream().write(18);
            System.out.println("main read: " + accepted[0].getInputStream().read()
                    + " status " + Thread.interrupted());

            // A platform thread is runnable in a socket call, and an interrupt leaves it there.
            Call write = new Call(false, () -> {
                client.getOutputStream().write(MORE_THAN_FITS);
                return "wrote";
            }).begun();
            System.out.println("platform write state " + write.thread.getState());
            write.thread.interrupt();
            accepted[0].getInputStream().skipNBytes(MORE_THAN_FITS.length);
            System.out.println("platform write: " + write.join());
            client.close();
            accepted[0].close();
        }
    }

    static void virtualInterrupt() throws Exception {
        ServerSocket server = new ServerSocket(0, 50, LOOP);
        Call accept = new Call(true, () -> server.accept()).waiting();
        accept.thread.interrupt();
        System.out.println("accept: " + accept.join() + " closed " + server.isClosed());

        try (ServerSocket other = new ServerSocket(0, 50, LOOP)) {
            Socket reading = new Socket(LOOP, other.getLocalPort());
            Socket writing = new Socket(LOOP, other.getLocalPort());
            Call read = new Call(true, () -> reading.getInputStream().read()).waiting();
            read.thread.interrupt();
            System.out.println("read: " + read.join() + " closed " + reading.isClosed()
                    + " connected " + reading.isConnected());
            Call write = new Call(true, () -> {
                writing.getOutputStream().write(MORE_THAN_FITS);
                return "wrote";
            }).waiting();
            write.thread.interrupt();
            System.out.println("write: " + write.join() + " closed " + writing.isClosed());

            Socket timed = new Socket(LOOP, other.getLocalPort());
            timed.setSoTimeout(600_000);
            Call timedRead = new Call(true, () -> timed.getInputStream().read()).waiting();
            System.out.println("timed read state " + timedRead.thread.getState());
            timedRead.thread.interrupt();
            System.out.println("timed read: " + timedRead.join());
        }

        // With its status set, a call that has nothing to wait for goes through.
        try (ServerSocket other = new ServerSocket(0, 50, LOOP);
                Socket near = new Socket(LOOP, other.getLocalPort());
                Socket far = other.accept()) {
            far.getOutputStream().write(19);
            while (near.getInputStream().available() == 0) {
                Thread.yield();
            }
            Call ready = new Call(true, () -> {
                Thread.currentThread().interrupt();
                near.getOutputStream().write(20);
                return near.getInputStream().read() + " available " + near.getInputStream().available();
            });
            System.out.println("interrupted with data: " + ready.join() + " closed "
                    + near.isClosed() + " sent " + far.getInputStream().read());
        }

        ServerSocket never = new ServerSocket(0, 50, LOOP);
        Socket[] made = {new Socket()};
        Call connect = new Call(true, () -> {
            Thread.currentThread().interrupt();
            made[0].connect(new InetSocketAddress(LOOP, never.getLocalPort()));
            return "connected";
        });
        System.out.println("interrupted connect: " + connect.join() + " closed "
                + made[0].isClosed() + " connected " + made[0].isConnected());
        // The connection above may have reached that listener, so this is another one.
        ServerSocket empty = new ServerSocket(0, 50, LOOP);
        Call pending = new Call(true, () -> {
            Thread.currentThread().interrupt();
            return empty.accept();
        });
        System.out.println("interrupted accept: " + pending.join() + " closed " + empty.isClosed());
    }

    /** A listener whose queue is full, so that the next connection waits. */
    static void connecting() throws Exception {
        try (ServerSocket server = new ServerSocket(0, 1, LOOP)) {
            InetSocketAddress at = new InetSocketAddress(LOOP, server.getLocalPort());
            List<Socket> queued = new ArrayList<>();
            Socket last = null;
            while (queued.size() < 20) {
                last = new Socket();
                try {
                    last.connect(at, 200);
                    queued.add(last);
                } catch (IOException full) {
                    System.out.println("connect: " + full.getClass().getName() + ": "
                            + full.getMessage() + " closed " + last.isClosed());
                    break;
                }
            }
            System.out.println("queued " + queued.size());

            Socket interrupted = new Socket();
            Call connect = new Call(true, () -> {
                interrupted.connect(at);
                return "connected";
            }).waiting();
            connect.thread.interrupt();
            System.out.println("waiting connect: " + connect.join() + " closed "
                    + interrupted.isClosed());

            Socket closed = new Socket();
            Call other = new Call(false, () -> {
                try {
                    closed.connect(at);
                    return "connected";
                } catch (SocketException ended) {
                    return "closed";
                }
            }).begun();
            closed.close();
            System.out.println("closed connect: " + other.join());
            for (Socket socket : queued) {
                socket.close();
            }
        }
    }

    public static void main(String[] args) throws Exception {
        for (boolean virtual : new boolean[] {false, true}) {
            System.out.println("virtual " + virtual);
            closedByAnother(virtual);
        }
        closedBetweenReads();
        behindAnother();
        if (FULL_QUEUE_WAITS) {
            secondConnect();
        }
        platformInterrupt();
        virtualInterrupt();
        if (FULL_QUEUE_WAITS) {
            connecting();
        }

        // The end of main ends the program beside daemon threads that wait.
        ServerSocket server = new ServerSocket(0, 50, LOOP);
        Socket client = new Socket(LOOP, server.getLocalPort());
        Socket accepted = server.accept();
        ServerSocket idle = new ServerSocket(0, 50, LOOP);
        Thread acceptor = new Thread(() -> {
            try {
                idle.accept();
            } catch (IOException ignored) {
                System.out.println("unreached");
            }
        });
        acceptor.setDaemon(true);
        acceptor.start();
        new Call(true, () -> accepted.getInputStream().read()).waiting();
        client.getOutputStream().flush();
        System.out.println("main ends");
    }
}
