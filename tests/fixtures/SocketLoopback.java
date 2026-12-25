import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;

/** One thread, both ends of its connections on loopback. Ports differ from run to run. */
public class SocketLoopback {
    static String masked(Object value, int... ports) {
        String text = String.valueOf(value);
        for (int i = 0; i < ports.length; i++) {
            text = text.replace(":" + ports[i], ":P" + i).replace("port=" + ports[i], "port=P" + i);
        }
        return text;
    }

    static void addresses(String label, Socket s, int... ports) {
        System.out.println(label + " " + masked(s, ports));
        System.out.println("  remote " + masked(s.getRemoteSocketAddress(), ports)
                + " local " + masked(s.getLocalSocketAddress(), ports));
        System.out.println("  inet " + s.getInetAddress() + " local " + s.getLocalAddress()
                + " port " + (s.getPort() > 0) + " local port " + (s.getLocalPort() > 0));
        System.out.println("  connected " + s.isConnected() + " bound " + s.isBound()
                + " closed " + s.isClosed());
    }

    static void exchange(InetAddress bind, InetAddress target) throws IOException {
        try (ServerSocket server = new ServerSocket(0, 0, bind)) {
            int listening = server.getLocalPort();
            System.out.println("server " + masked(server, listening) + " at " + server.getInetAddress()
                    + " " + masked(server.getLocalSocketAddress(), listening));
            Socket client = new Socket(target, listening);
            Socket accepted = server.accept();
            int caller = client.getLocalPort();
            System.out.println("ports match " + (accepted.getPort() == caller) + " "
                    + (accepted.getLocalPort() == listening) + " " + (client.getPort() == listening));
            addresses("client", client, listening, caller);
            addresses("accepted", accepted, listening, caller);

            OutputStream out = client.getOutputStream();
            InputStream in = accepted.getInputStream();
            System.out.println("same streams " + (out == client.getOutputStream()) + " "
                    + (in == accepted.getInputStream()));
            out.write('h');
            out.write("ello, world".getBytes());
            System.out.println("first " + (char) in.read());
            byte[] buffer = new byte[64];
            int got = 0;
            while (got < 11) {
                got += in.read(buffer, got, buffer.length - got);
            }
            System.out.println("rest " + new String(buffer, 0, got));
            System.out.println("available " + in.available());
            accepted.getOutputStream().write(new byte[] {1, 2, 3, -1});
            for (int i = 0; i < 4; i++) {
                System.out.println("back " + client.getInputStream().read());
            }
            client.close();
            System.out.println("end " + in.read() + " " + in.read(buffer) + " " + in.read(buffer, 0, 0)
                    + " available " + in.available() + " skip " + in.skip(10));
            accepted.close();
            System.out.println("end after close " + in.read());
            addresses("closed client", client, listening, caller);
            server.close();
            System.out.println("closed server " + masked(server, listening) + " closed "
                    + server.isClosed() + " bound " + server.isBound() + " port "
                    + (server.getLocalPort() == listening) + " " + server.getInetAddress());
        }
    }

    public static void main(String[] args) throws IOException {
        InetAddress loop = InetAddress.getLoopbackAddress();
        InetAddress loop6 = InetAddress.ofLiteral("::1");
        exchange(loop, loop);
        exchange(loop6, loop6);
        exchange(null, loop);
        exchange(null, loop6);
        exchange(InetAddress.ofLiteral("0.0.0.0"), loop6);
        exchange(InetAddress.ofLiteral("::"), loop);

        // A large transfer in one call, both ways, in pieces on the reading side.
        try (ServerSocket server = new ServerSocket(0, 50, loop);
                Socket client = new Socket(loop, server.getLocalPort());
                Socket accepted = server.accept()) {
            byte[] sent = new byte[20000];
            for (int i = 0; i < sent.length; i++) {
                sent[i] = (byte) (i * 31);
            }
            client.getOutputStream().write(sent);
            byte[] received = accepted.getInputStream().readNBytes(sent.length);
            System.out.println("large " + java.util.Arrays.equals(sent, received));
        }

        ServerSocket unbound = new ServerSocket();
        System.out.println(unbound + " " + unbound.getInetAddress() + " " + unbound.getLocalPort()
                + " " + unbound.getLocalSocketAddress() + " " + unbound.getReuseAddress()
                + " " + unbound.getSoTimeout());
        unbound.bind(null);
        System.out.println("bound " + unbound.isBound() + " " + unbound.getInetAddress());
        unbound.close();
        unbound.close();

        Socket fresh = new Socket();
        System.out.println(fresh + " " + fresh.getInetAddress() + " " + fresh.getLocalAddress() + " "
                + fresh.getPort() + " " + fresh.getLocalPort() + " " + fresh.getRemoteSocketAddress()
                + " " + fresh.getLocalSocketAddress());
        System.out.println(fresh.getSoTimeout() + " " + fresh.getSoLinger() + " "
                + fresh.getTcpNoDelay() + " " + fresh.getKeepAlive() + " " + fresh.getReuseAddress());
        fresh.setSoLinger(true, 300);
        System.out.println("linger " + fresh.getSoLinger());
        fresh.setSoLinger(false, -1);
        System.out.println("linger " + fresh.getSoLinger());
        fresh.bind(new InetSocketAddress(loop, 0));
        System.out.println("bound " + fresh.isBound() + " " + fresh.getLocalAddress() + " " + fresh);
        try (ServerSocket server = new ServerSocket(0, 50, loop)) {
            fresh.connect(new InetSocketAddress(loop, server.getLocalPort()), 60_000);
            System.out.println("connected " + fresh.isConnected());
        }
        fresh.close();
        fresh.close();
        System.out.println("after " + fresh.getLocalAddress() + " " + (fresh.getLocalPort() > 0)
                + " " + (fresh.getLocalSocketAddress() != null) + " " + fresh.isBound());

        // Connecting to the wildcard address reaches this machine by the address of its name.
        try (ServerSocket server = new ServerSocket(0);
                Socket client = new Socket(InetAddress.ofLiteral("0.0.0.0"), server.getLocalPort())) {
            System.out.println("wildcard " + client.getInetAddress().equals(InetAddress.getLocalHost()));
        }
    }
}
