import java.io.*;
import java.net.*;
import java.util.*;

/** Every option of the two classes on new, bound, connected and closed sockets. */
public class SocketOptionValues {
    interface Call { Object run() throws Exception; }

    static String p(Call c) {
        try {
            return String.valueOf(c.run());
        } catch (Exception e) {
            return "!" + e.getClass().getSimpleName() + ": " + e.getMessage();
        }
    }

    static void q(String label, Call c) { System.out.println(label + " = " + p(c)); }

    static void gets(String label, Socket s) {
        System.out.println(label + ": nodelay " + p(() -> s.getTcpNoDelay()) + " linger " + p(() -> s.getSoLinger())
                + " oob " + p(() -> s.getOOBInline()) + " timeout " + p(() -> s.getSoTimeout())
                + " snd " + p(() -> s.getSendBufferSize()) + " rcv " + p(() -> s.getReceiveBufferSize())
                + " keep " + p(() -> s.getKeepAlive()) + " tc " + p(() -> s.getTrafficClass())
                + " reuse " + p(() -> s.getReuseAddress()) + " in " + s.isInputShutdown() + " out " + s.isOutputShutdown()
               );
    }

    static void gets(String label, ServerSocket s) {
        System.out.println(label + ": timeout " + p(() -> s.getSoTimeout()) + " rcv " + p(() -> s.getReceiveBufferSize())
                + " reuse " + p(() -> s.getReuseAddress()));
    }

    static final List<SocketOption<?>> ALL = List.of(StandardSocketOptions.SO_BROADCAST, StandardSocketOptions.SO_KEEPALIVE,
            StandardSocketOptions.SO_SNDBUF, StandardSocketOptions.SO_RCVBUF, StandardSocketOptions.SO_REUSEADDR,
            StandardSocketOptions.SO_REUSEPORT, StandardSocketOptions.SO_LINGER, StandardSocketOptions.IP_TOS,
            StandardSocketOptions.IP_MULTICAST_TTL,
            StandardSocketOptions.IP_MULTICAST_LOOP, StandardSocketOptions.TCP_NODELAY);

    static void options(String label, Socket s) {
        for (var o : ALL) q(label + " " + o.name(), () -> s.getOption(o));
    }

    static void options(String label, ServerSocket s) {
        for (var o : ALL) q(label + " " + o.name(), () -> s.getOption(o));
    }

    static <T> Object set(Socket s, SocketOption<T> o, Object v) throws IOException {
        @SuppressWarnings("unchecked") T t = (T) v;
        Socket r = s.setOption(o, t);
        return (r == s) + " -> " + s.getOption(o);
    }

    static <T> Object set(ServerSocket s, SocketOption<T> o, Object v) throws IOException {
        @SuppressWarnings("unchecked") T t = (T) v;
        ServerSocket r = s.setOption(o, t);
        return (r == s) + " -> " + s.getOption(o);
    }

    static void setters(String label, Socket s) {
        q(label + " nodelay true", () -> { s.setTcpNoDelay(true); return s.getTcpNoDelay(); });
        q(label + " keep true", () -> { s.setKeepAlive(true); return s.getKeepAlive(); });
        q(label + " reuse true", () -> { s.setReuseAddress(true); return s.getReuseAddress(); });
        q(label + " oob true", () -> { s.setOOBInline(true); return s.getOOBInline(); });
        for (int v : new int[] {-1, 0, 1, 1000, 4096, 100000, 212992, 1 << 30, Integer.MAX_VALUE}) {
            q(label + " snd " + v, () -> { s.setSendBufferSize(v); return s.getSendBufferSize(); });
            q(label + " rcv " + v, () -> { s.setReceiveBufferSize(v); return s.getReceiveBufferSize(); });
        }
        for (int v : new int[] {-1, 0, 1, 2, 4, 8, 16, 28, 29, 32, 40, 96, 184, 224, 252, 255, 256}) {
            q(label + " tc " + v, () -> { s.setTrafficClass(v); return s.getTrafficClass(); });
        }
        q(label + " linger on 7", () -> { s.setSoLinger(true, 7); return s.getSoLinger(); });
        q(label + " linger off -5", () -> { s.setSoLinger(false, -5); return s.getSoLinger(); });
        q(label + " linger on -1", () -> { s.setSoLinger(true, -1); return s.getSoLinger(); });
        q(label + " perf", () -> { s.setPerformancePreferences(1, -2, 3); return "ok"; });
    }

    static void generic(String label, Socket s) {
        for (var o : ALL) {
            Object[] values = o.type() == Boolean.class ? new Object[] {true, false, null, 1}
                    // SocketLinger has the longer linger times, where macOS has a limit.
                    : o == StandardSocketOptions.SO_LINGER ? new Object[] {-5, -1, 0, 1, null, "x", 256}
                    : o.type() == Integer.class ? new Object[] {-5, -1, 0, 1, 5000, 100000, null, "x", 256} : new Object[] {null};
            for (Object v : values) q(label + " set " + o.name() + " " + v, () -> set(s, o, v));
        }
        q(label + " set null name", () -> set(s, null, 1));
        q(label + " get null name", () -> s.getOption(null));
    }

    /** The names of the options that java.net declares; a JVM lists those of jdk.net too. */
    static List<String> standard(Set<SocketOption<?>> options) {
        return options.stream().map(Object::toString)
                .filter(n -> !n.startsWith("TCP_KEEP") && !n.equals("TCP_QUICKACK") && !n.equals("SO_INCOMING_NAPI_ID"))
                .sorted().toList();
    }

    static SocketOption<String> OWN = new SocketOption<String>() {
        public String name() { return "OWN"; }
        public Class<String> type() { return String.class; }
        @Override
        public String toString() {
            return "own";
        }
    };

    public static void main(String[] args) throws Exception {
        InetAddress loop = InetAddress.getByName("127.0.0.1");
        for (var o : ALL) System.out.println("option " + o + " | " + o.name() + " | " + o.type().getSimpleName());
        q("supported socket", () -> standard(new Socket().supportedOptions()));
        q("supported server", () -> standard(new ServerSocket().supportedOptions()));
        q("supported mutate", () -> new Socket().supportedOptions().add(OWN));
        q("supported same", () -> new Socket().supportedOptions() == new Socket().supportedOptions());

        Socket fresh = new Socket();
        gets("new", fresh);
        options("new", fresh);
        q("new own", () -> fresh.getOption(OWN));
        q("new set own", () -> fresh.setOption(OWN, "x"));
        setters("new", fresh);
        gets("new after", fresh);
        q("new shutin", () -> { fresh.shutdownInput(); return "ok"; });
        q("new shutout", () -> { fresh.shutdownOutput(); return "ok"; });
        q("new urgent", () -> { fresh.sendUrgentData(1); return "ok " + fresh.isBound(); });
        Socket g = new Socket();
        generic("new", g);
        g.close();
        gets("closed new", g);
        options("closed", g);
        setters("closed", g);
        generic("closed", g);
        q("closed own", () -> g.getOption(OWN));
        q("closed set own", () -> g.setOption(OWN, "x"));
        q("closed supported", () -> standard(g.supportedOptions()).size());
        q("closed shutin", () -> { g.shutdownInput(); return "ok"; });
        q("closed shutout", () -> { g.shutdownOutput(); return "ok"; });
        q("closed urgent", () -> { g.sendUrgentData(1); return "ok"; });

        try (ServerSocket server = new ServerSocket(0, 50, loop)) {
            gets("server bound", server);
            options("server", server);
            Socket c = new Socket(loop, server.getLocalPort());
            Socket a = server.accept();
            gets("connected", c);
            gets("accepted", a);
            options("connected", c);
            setters("connected", c);
            gets("connected after", c);
            generic("accepted", a);
            c.close();
            a.close();
            gets("closed connected", c);
        }
        ServerSocket unbound = new ServerSocket();
        gets("server unbound", unbound);
        for (var o : ALL) {
            Object[] values = o.type() == Boolean.class ? new Object[] {true, false, null}
                    : o.type() == Integer.class ? new Object[] {-1, 0, 5000, 184, null} : new Object[] {null};
            for (Object v : values) q("server set " + o.name() + " " + v, () -> set(unbound, o, v));
        }
        q("server set own", () -> unbound.setOption(OWN, "x"));
        q("server get own", () -> unbound.getOption(OWN));
        for (int v : new int[] {-1, 0, 1, 100000, Integer.MAX_VALUE}) {
            q("server rcv " + v, () -> { unbound.setReceiveBufferSize(v); return unbound.getReceiveBufferSize(); });
        }
        q("server reuse false", () -> { unbound.setReuseAddress(false); return unbound.getReuseAddress(); });
        q("server timeout", () -> { unbound.setSoTimeout(-1); return ""; });
        q("server perf", () -> { unbound.setPerformancePreferences(0, 0, 0); return "ok"; });
        unbound.close();
        gets("server closed", unbound);
        options("server closed", unbound);
        q("closed rcv 0", () -> { unbound.setReceiveBufferSize(0); return ""; });
        q("closed rcv 5", () -> { unbound.setReceiveBufferSize(5); return ""; });
        q("closed reuse", () -> { unbound.setReuseAddress(true); return ""; });
        q("closed server perf", () -> { unbound.setPerformancePreferences(0, 0, 0); return "ok"; });
        q("closed supported", () -> standard(unbound.supportedOptions()).size());

        // what an accepted socket takes from its listener
        ServerSocket s2 = new ServerSocket();
        s2.setReceiveBufferSize(5000);
        s2.setSoTimeout(5000);
        s2.bind(new InetSocketAddress(loop, 0));
        Socket c2 = new Socket();
        c2.setSendBufferSize(5000);
        c2.setReceiveBufferSize(5000);
        c2.setTrafficClass(16);
        c2.setReuseAddress(true);
        c2.connect(s2.getLocalSocketAddress());
        gets("set then connected", c2);
        gets("accepted from set", s2.accept());
    }
}
