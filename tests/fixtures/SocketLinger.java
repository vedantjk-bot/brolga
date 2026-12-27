import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.net.StandardSocketOptions;

/** Linger times up to the longest a system has, and how long a close waits with one. */
public class SocketLinger {
    public static void main(String[] args) throws Exception {
        for (int seconds : new int[] {1, 327, 328, 5000, 65_535, 100_000}) {
            try (Socket socket = new Socket()) {
                socket.setSoLinger(true, seconds);
                int first = socket.getSoLinger();
                socket.setSoLinger(false, 0);
                socket.setOption(StandardSocketOptions.SO_LINGER, seconds);
                System.out.println(seconds + ": " + first + " "
                        + socket.getOption(StandardSocketOptions.SO_LINGER));
            }
        }
        Thread other = new Thread(() -> {
            try {
                Thread.sleep(600_000);
            } catch (InterruptedException ended) {
                // The close ran beside this thread.
            }
        });
        other.start();
        InetAddress loop = InetAddress.getLoopbackAddress();
        try (ServerSocket server = new ServerSocket()) {
            // The peer reads nothing and has little room, so much of this stays in the near end. macOS
            // gives the peer more room than asked for, and the near end as much as asked for. No write
            // waits, because the JVM's close may return at once beside one that does.
            server.setReceiveBufferSize(4096);
            server.bind(new InetSocketAddress(loop, 0));
            Socket near = new Socket();
            near.setSendBufferSize(6_000_000);
            near.connect(server.getLocalSocketAddress());
            Socket far = server.accept();
            near.getOutputStream().write(new byte[near.getSendBufferSize() / 2]);
            near.setSoLinger(true, 1);
            long start = System.nanoTime();
            near.close();
            System.out.println("waited a second: " + (System.nanoTime() - start > 900_000_000L));
            far.close();
        }
        other.interrupt();
        other.join();
    }
}
