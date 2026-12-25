package java.net;

import java.io.IOException;
import java.util.Objects;
import java.util.Set;

import brolga.internal.NativeFiles;
import brolga.internal.NativeSockets;
import brolga.internal.Threads;

/**
 * What {@link Socket} and {@link ServerSocket} share: the runtime's handle of one system socket,
 * whether it was closed, and the exception each failed call stands for.
 */
final class SocketHandle {
    private static final long NONE = -1;

    private long handle = NONE;
    private boolean closed;

    /** Takes over a handle that is already open. */
    void adopt(long handle) {
        this.handle = handle;
    }

    boolean isClosed() {
        return closed;
    }

    /** What a method of the socket throws once it is closed. */
    void ensureOpen() throws SocketException {
        if (closed) {
            throw new SocketException("Socket is closed");
        }
    }

    /** What a method of a socket's stream throws once it is closed. */
    void ensureReadable() throws SocketException {
        if (closed) {
            throw new SocketException("Socket closed");
        }
    }

    /** The handle, opening the system's socket the first time. */
    private long handle() throws SocketException {
        if (handle == NONE) {
            long opened = NativeSockets.open(InetAddress.IPV4_ONLY);
            if (opened < 0) {
                throw new SocketException(NativeFiles.message((int) -opened));
            }
            handle = opened;
        }
        return handle;
    }

    private static boolean onVirtualThread() {
        return Threads.cooperative() && Thread.currentThread().isVirtual();
    }

    private static void check(int result) throws SocketException {
        if (result < 0) {
            throw new SocketException(NativeFiles.message(-result));
        }
    }

    /**
     * The exception for a failed call that may have waited: {@code code} is what the call
     * returned. An interrupt closes the socket.
     */
    IOException failure(int code, String timedOut) throws IOException {
        if (code == NativeSockets.CLOSED) {
            return new SocketException("Socket closed");
        }
        if (code == NativeSockets.TIMED_OUT) {
            return new SocketTimeoutException(timedOut);
        }
        if (code == NativeSockets.INTERRUPTED) {
            close();
            return new SocketException("Closed by interrupt");
        }
        return new SocketException(NativeFiles.message(-code));
    }

    static InetSocketAddress localEnd(SocketAddress bindpoint) throws SocketException {
        if (bindpoint == null) {
            return new InetSocketAddress(0);
        }
        if (!(bindpoint instanceof InetSocketAddress at)) {
            throw new IllegalArgumentException("Unsupported address type");
        }
        if (at.isUnresolved()) {
            throw new SocketException("Unresolved address");
        }
        return at;
    }

    private static int scope(InetAddress address) {
        return address instanceof Inet6Address six ? six.getScopeId() : 0;
    }

    /** The address a call stored into {@code bytes} and {@code out}. */
    static InetAddress address(byte[] bytes, int[] out) {
        byte[] used = new byte[out[0]];
        System.arraycopy(bytes, 0, used, 0, used.length);
        if (used.length == Inet4Address.BYTES) {
            return new Inet4Address(null, used);
        }
        return new Inet6Address(null, used, out[2], out[2] != 0);
    }

    /** An IPv4-only program has no IPv6 address to reach (probe `Corners`). */
    private static void checkFamily(InetAddress address) throws SocketException {
        if (InetAddress.IPV4_ONLY && address instanceof Inet6Address) {
            throw new SocketException("IPv6 protocol family unavailable");
        }
    }

    void bind(InetSocketAddress at) throws SocketException {
        InetAddress address = at.getAddress();
        checkFamily(address);
        int result = NativeSockets.bind(handle(), address.address, at.getPort(), scope(address));
        if (result == -NativeSockets.EINVAL) {
            // The socket has a local end already, as one that is connecting does.
            throw new SocketException(NativeFiles.message(-result));
        }
        if (result < 0) {
            throw new BindException(NativeFiles.message(-result));
        }
    }

    void listen(int backlog) throws SocketException {
        int result = NativeSockets.listen(handle(), backlog);
        if (result < 0) {
            throw new BindException(NativeFiles.message(-result));
        }
    }

    void localName(byte[] address, int[] out) throws SocketException {
        check(NativeSockets.name(handle(), false, address, out));
    }

    void connect(InetAddress to, int port, int timeout) throws IOException {
        checkFamily(to);
        int result = NativeSockets.connect(
                handle(), to.address, port, scope(to), timeout, onVirtualThread());
        boolean waited = timeout > 0 || onVirtualThread();
        if (result == -NativeSockets.ECONNREFUSED && waited) {
            // The message says more with a time limit or on a virtual thread (probe `Refused`).
            throw new ConnectException(NativeFiles.message(-result) + " (connect failed)");
        }
        if (result == -NativeSockets.ECONNRESET && waited) {
            // macOS resets a connection that a full queue has no room for (`SocketLimitsProbe`).
            throw new SocketException(NativeFiles.message(-result) + " (connect failed)");
        }
        if (result == -NativeSockets.EADDRNOTAVAIL) {
            // No local port is free, or on macOS the port to connect to is 0 (`SocketLimitsProbe`).
            throw new BindException(NativeFiles.message(-result));
        }
        if (result == -NativeSockets.ECONNREFUSED || result == -NativeSockets.ETIMEDOUT) {
            throw new ConnectException(NativeFiles.message(-result));
        }
        if (result == -NativeSockets.EHOSTUNREACH) {
            throw new NoRouteToHostException(NativeFiles.message(-result));
        }
        if (result < 0) {
            throw failure(result, "Connect timed out");
        }
    }

    /** The handle of the next connection, whose peer is stored into {@code address} and {@code out}. */
    long accept(int timeout, byte[] address, int[] out) throws IOException {
        long result = NativeSockets.accept(handle(), timeout, onVirtualThread(), address, out);
        if (result < 0) {
            throw failure((int) result, "Accept timed out");
        }
        return result;
    }

    int read(byte[] buffer, int offset, int length, int timeout) throws SocketException {
        return NativeSockets.read(handle(), buffer, offset, length, timeout, onVirtualThread());
    }

    void write(byte[] buffer, int offset, int length) throws IOException {
        int result = NativeSockets.write(handle(), buffer, offset, length, onVirtualThread());
        if (result < 0) {
            throw failure(result, "Write timed out");
        }
    }

    /** Sends one urgent byte. What the system says of a failure is a plain exception. */
    void urgent(byte data) throws IOException {
        int result = NativeSockets.urgent(handle(), new byte[] {data}, onVirtualThread());
        if (result == NativeSockets.CLOSED || result == NativeSockets.INTERRUPTED) {
            throw failure(result, "Write timed out");
        }
        if (result < 0) {
            throw new IOException(NativeFiles.message(-result));
        }
    }

    void shutdown(boolean output) throws SocketException {
        check(NativeSockets.shutdown(handle(), output));
    }

    int available() throws SocketException {
        int result = NativeSockets.available(handle());
        check(result);
        return result;
    }

    void setOption(int option, int value) throws SocketException {
        ensureOpen();
        check(NativeSockets.setOption(handle(), option, value));
    }

    int option(int option) throws SocketException {
        ensureOpen();
        long value = NativeSockets.getOption(handle(), option);
        if (value < NativeSockets.OPTION_FAILED / 2) {
            check((int) (value - NativeSockets.OPTION_FAILED));
        }
        return (int) value;
    }

    /** The options a connection has, and those a listener has (probe `Options`). Each set is its own
     * class, so that a program that asks for no option by its {@link SocketOption} links none. */
    static final class ConnectionOptions {
        static final Set<SocketOption<?>> ALL = Set.of(
            StandardSocketOptions.SO_KEEPALIVE,
            StandardSocketOptions.SO_SNDBUF,
            StandardSocketOptions.SO_RCVBUF,
            StandardSocketOptions.SO_REUSEADDR,
            StandardSocketOptions.SO_REUSEPORT,
            StandardSocketOptions.SO_LINGER,
            StandardSocketOptions.IP_TOS,
            StandardSocketOptions.TCP_NODELAY);
    }

    static final class ListenerOptions {
        static final Set<SocketOption<?>> ALL = Set.of(
            StandardSocketOptions.SO_RCVBUF,
            StandardSocketOptions.SO_REUSEADDR,
            StandardSocketOptions.SO_REUSEPORT,
            StandardSocketOptions.IP_TOS);
    }

    static final int LONGEST_LINGER = 65535;

    /** The runtime's number of an option a socket has. */
    private static int number(SocketOption<?> name) {
        if (name == StandardSocketOptions.SO_KEEPALIVE) {
            return NativeSockets.KEEP_ALIVE;
        }
        if (name == StandardSocketOptions.SO_SNDBUF) {
            return NativeSockets.SEND_BUFFER;
        }
        if (name == StandardSocketOptions.SO_RCVBUF) {
            return NativeSockets.RECEIVE_BUFFER;
        }
        if (name == StandardSocketOptions.SO_REUSEADDR) {
            return NativeSockets.REUSE_ADDRESS;
        }
        if (name == StandardSocketOptions.SO_REUSEPORT) {
            return NativeSockets.REUSE_PORT;
        }
        if (name == StandardSocketOptions.SO_LINGER) {
            return NativeSockets.LINGER;
        }
        if (name == StandardSocketOptions.IP_TOS) {
            return NativeSockets.TRAFFIC_CLASS;
        }
        return NativeSockets.NO_DELAY;
    }

    /** A null name, then a closed socket, then an option the socket lacks. */
    private void checkOption(Set<SocketOption<?>> supported, SocketOption<?> name)
            throws SocketException {
        Objects.requireNonNull(name);
        ensureOpen();
        if (!supported.contains(name)) {
            throw new UnsupportedOperationException("'" + name + "' not supported");
        }
    }

    void setOption(Set<SocketOption<?>> supported, SocketOption<?> name, Object value)
            throws SocketException {
        checkOption(supported, name);
        int number;
        if (name.type() == Boolean.class && value instanceof Boolean on) {
            number = on ? 1 : 0;
        } else if (name.type() == Integer.class && value instanceof Integer given) {
            number = given;
        } else {
            throw new IllegalArgumentException("Invalid value '" + value + "'");
        }
        if (name == StandardSocketOptions.SO_SNDBUF || name == StandardSocketOptions.SO_RCVBUF) {
            if (number < 0) {
                throw new IllegalArgumentException("Invalid send/receive buffer size");
            }
        } else if (name == StandardSocketOptions.IP_TOS) {
            if (number < 0 || number > 255) {
                throw new IllegalArgumentException("Invalid IP_TOS value");
            }
        } else if (name == StandardSocketOptions.SO_LINGER) {
            number = number < 0 ? -1 : Math.min(number, LONGEST_LINGER);
        }
        setOption(number(name), number);
    }

    @SuppressWarnings("unchecked")
    <T> T option(Set<SocketOption<?>> supported, SocketOption<T> name) throws SocketException {
        checkOption(supported, name);
        int value = option(number(name));
        return (T) (name.type() == Boolean.class ? (Object) (value != 0) : (Object) value);
    }

    /** Keeps the operation's exception when closing its handle also fails. */
    void closeAfterFailure(Throwable failed) {
        try {
            close();
        } catch (Throwable closing) {
            failed.addSuppressed(closing);
        }
    }

    /** Ends every call that waits on the socket and closes it. A second close does nothing. */
    void close() throws IOException {
        if (closed) {
            return;
        }
        closed = true;
        if (handle != NONE) {
            int result = NativeSockets.close(handle);
            if (result < 0) {
                throw new SocketException(NativeFiles.message(-result));
            }
        }
    }
}
