package relay;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.InetAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;

/**
 * The stub upstream. It writes its port and a port that refuses to a file, then serves one
 * connection at a time until it is killed.
 */
public final class Upstream {
    static final String ITEMS = items(12);
    /** The benchmark's reply, about 9 KB. */
    static final String MANY = items(100);

    static String items(int count) {
        StringBuilder out = new StringBuilder("{ \"items\" : [");
        for (int i = 0; i < count; i++) {
            out.append(i == 0 ? "" : ",\n ")
                    .append("{\"id\":").append(i)
                    .append(",\"name\":\"item \\\"").append(i).append("\\\" \\u00e9\\t€\"")
                    .append(",\"price\":").append(i * 7 % 10).append(".1")
                    .append(",\"tags\":[\"").append(i % 2 == 0 ? "even" : "odd").append("\",\"all\"]")
                    .append(",\"active\":").append(i % 5 != 0).append(",\"note\":null}");
        }
        return out.append("]}").toString();
    }

    public static void main(String[] args) throws IOException, InterruptedException {
        boolean log = args.length < 2;
        InetAddress loopback = InetAddress.getLoopbackAddress();
        try (ServerSocket server = new ServerSocket(0, 1024, loopback);
                // The near port of an open connection stays taken and refuses. One that is only bound
                // refuses on Linux, but on macOS a connect to it waits about 8 seconds and gives up.
                ServerSocket other = new ServerSocket(0, 1, loopback);
                Socket refusing = new Socket(loopback, other.getLocalPort())) {
            Files.writeString(Path.of(args[0]),
                    server.getLocalPort() + " " + refusing.getLocalPort() + "\n");
            for (int connection = 1; ; connection++) {
                try (Socket socket = server.accept()) {
                    socket.setTcpNoDelay(true);
                    serve(socket, connection, log);
                } catch (IOException | HttpError ignored) {
                    // The relay gave the connection up.
                }
            }
        }
    }

    private static void serve(Socket socket, int connection, boolean log)
            throws IOException, InterruptedException, HttpError {
        InputStream in = socket.getInputStream();
        OutputStream out = socket.getOutputStream();
        HttpReader reader = new HttpReader(false, 1 << 21);
        byte[] chunk = new byte[4096];
        while (true) {
            Message request = reader.next();
            if (request == null) {
                int got = in.read(chunk);
                if (got < 0) {
                    return;
                }
                reader.add(chunk, 0, got);
                continue;
            }
            if (log) {
                System.out.println("connection " + connection + ": " + request.first + " "
                        + request.second + " " + request.headers + " "
                        + new String(request.body, StandardCharsets.UTF_8));
                System.out.flush();
            }
            int query = request.second.indexOf('?');
            String path = query < 0 ? request.second : request.second.substring(0, query);
            switch (path) {
                case "/items" -> send(out, "200 OK", "application/json", ITEMS);
                case "/many" -> send(out, "200 OK", "application/json", MANY);
                case "/chunked" -> {
                    text(out, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            + "Transfer-Encoding: chunked\r\n\r\n");
                    byte[] body = ITEMS.getBytes(StandardCharsets.UTF_8);
                    for (int at = 0; at < body.length; at += 97) {
                        int size = Math.min(97, body.length - at);
                        text(out, Integer.toHexString(size) + ";n=1\r\n");
                        out.write(body, at, size);
                        text(out, "\r\n");
                        Thread.sleep(1);
                    }
                    text(out, "0\r\nX-Trailer: t\r\n\r\n");
                }
                case "/pieces" -> {
                    String all = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                            + "Content-Length: " + ITEMS.getBytes(StandardCharsets.UTF_8).length
                            + "\r\n\r\n" + ITEMS;
                    byte[] bytes = all.getBytes(StandardCharsets.UTF_8);
                    for (int at = 0; at < bytes.length; at += 31) {
                        out.write(bytes, at, Math.min(31, bytes.length - at));
                        Thread.sleep(2);
                    }
                }
                case "/never" -> {
                    while (in.read(chunk) >= 0) {
                        // Silent until the relay gives up.
                    }
                    return;
                }
                case "/short" -> {
                    text(out, "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nonly this");
                    return;
                }
                case "/drop" -> {
                    return;
                }
                case "/closing" -> {
                    send(out, "200 OK", "text/plain", "then closed");
                    return;
                }
                case "/until-close" -> {
                    text(out, "HTTP/1.1 200 OK\r\nContent-Type: text/plain\r\n"
                            + "Connection: close\r\n\r\nto the end");
                    return;
                }
                case "/big" -> send(out, "200 OK", "text/plain", "0123456789abcdef".repeat(1 << 20));
                case "/bad" -> send(out, "200 OK", "application/json", "{\"items\":[1,");
                case "/garbage" -> {
                    text(out, "HELLO\r\n\r\n");
                    return;
                }
                case "/echo" -> send(out, "200 OK", "application/octet-stream",
                        new String(request.body, StandardCharsets.UTF_8));
                default -> send(out, "404 Not Found", "text/plain", "no such thing");
            }
        }
    }

    private static void text(OutputStream out, String text) throws IOException {
        out.write(text.getBytes(StandardCharsets.UTF_8));
    }

    private static void send(OutputStream out, String status, String type, String body)
            throws IOException {
        byte[] bytes = body.getBytes(StandardCharsets.UTF_8);
        byte[] head = ("HTTP/1.1 " + status + "\r\nContent-Type: " + type + "\r\nContent-Length: "
                + bytes.length + "\r\n\r\n").getBytes(StandardCharsets.UTF_8);
        byte[] all = new byte[head.length + bytes.length];
        System.arraycopy(head, 0, all, 0, head.length);
        System.arraycopy(bytes, 0, all, head.length, bytes.length);
        out.write(all);
    }
}
