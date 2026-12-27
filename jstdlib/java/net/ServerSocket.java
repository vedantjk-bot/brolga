package java.net;

import java.io.IOException;
import java.util.Set;

import brolga.internal.NativeSockets;

/** A TCP socket that takes connections. */
public class ServerSocket implements java.io.Closeable {
    private static final int BACKLOG = 50;

    private final SocketHandle socket = new SocketHandle();

    /** The address this was bound to, as it was given, and null until then. */
    private InetAddress address;

    private int localPort;
    private int timeout;
    private boolean reuseSet;

    public ServerSocket() throws IOException {}

    public ServerSocket(int port) throws IOException {
        this(port, BACKLOG, null);
    }

    public ServerSocket(int port, int backlog) throws IOException {
        this(port, backlog, null);
    }

    public ServerSocket(int port, int backlog, InetAddress bindAddr) throws IOException {
        if (port < 0 || port > 0xffff) {
            throw new IllegalArgumentException("Port value out of range: " + port);
        }
        try {
            listen(new InetSocketAddress(bindAddr, port), backlog);
        } catch (Throwable failed) {
            socket.close();
            throw failed;
        }
    }

    public void bind(SocketAddress endpoint) throws IOException {
        bind(endpoint, BACKLOG);
    }

    public void bind(SocketAddress endpoint, int backlog) throws IOException {
        socket.ensureOpen();
        if (address != null) {
            throw new SocketException("Already bound");
        }
        listen(SocketHandle.localEnd(endpoint), backlog);
    }

    private void listen(InetSocketAddress at, int backlog) throws SocketException {
        allowReuse();
        socket.bind(at);
        socket.listen(backlog < 1 ? BACKLOG : backlog);
        byte[] bytes = new byte[Inet6Address.BYTES];
        int[] out = new int[3];
        socket.localName(bytes, out);
        localPort = out[1];
        address = at.getAddress();
    }

    /** A port can be bound again while connections of an earlier listener are still closing. */
    private void allowReuse() throws SocketException {
        if (!reuseSet) {
            socket.setOption(NativeSockets.REUSE_ADDRESS, 1);
            reuseSet = true;
        }
    }

    public Socket accept() throws IOException {
        socket.ensureOpen();
        if (address == null) {
            throw new SocketException("Socket is not bound yet");
        }
        byte[] bytes = new byte[Inet6Address.BYTES];
        int[] out = new int[3];
        SocketHandle accepted = new SocketHandle();
        try {
            accepted.adopt(socket.accept(timeout, bytes, out));
            return new Socket(accepted, SocketHandle.address(bytes, out), out[1]);
        } catch (Throwable failed) {
            accepted.closeAfterFailure(failed);
            throw failed;
        }
    }

    public InetAddress getInetAddress() {
        return address;
    }

    public int getLocalPort() {
        return address == null ? -1 : localPort;
    }

    public SocketAddress getLocalSocketAddress() {
        return address == null ? null : new InetSocketAddress(address, localPort);
    }

    public void setSoTimeout(int timeout) throws SocketException {
        socket.ensureOpen();
        if (timeout < 0) {
            throw new IllegalArgumentException("timeout < 0");
        }
        this.timeout = timeout;
    }

    public int getSoTimeout() throws IOException {
        socket.ensureOpen();
        return timeout;
    }

    public boolean getReuseAddress() throws SocketException {
        socket.ensureOpen();
        allowReuse();
        return socket.option(NativeSockets.REUSE_ADDRESS) != 0;
    }

    public void setReuseAddress(boolean on) throws SocketException {
        socket.setOption(NativeSockets.REUSE_ADDRESS, on ? 1 : 0);
        reuseSet = true;
    }

    /** The size is looked at before whether the socket is closed (probe `Options`). */
    public void setReceiveBufferSize(int size) throws SocketException {
        if (size <= 0) {
            throw new IllegalArgumentException("negative receive size");
        }
        socket.setOption(NativeSockets.RECEIVE_BUFFER, size);
    }

    public int getReceiveBufferSize() throws SocketException {
        return socket.option(NativeSockets.RECEIVE_BUFFER);
    }

    /** A hint for a choice between protocols, and there is only TCP. */
    public void setPerformancePreferences(int connectionTime, int latency, int bandwidth) {}

    public <T> ServerSocket setOption(SocketOption<T> name, T value) throws IOException {
        socket.setOption(SocketHandle.ListenerOptions.ALL, name, value);
        if (name == StandardSocketOptions.SO_REUSEADDR) {
            reuseSet = true;
        }
        return this;
    }

    public <T> T getOption(SocketOption<T> name) throws IOException {
        if (name == StandardSocketOptions.SO_REUSEADDR && !isClosed()) {
            allowReuse();
        }
        return socket.option(SocketHandle.ListenerOptions.ALL, name);
    }

    public Set<SocketOption<?>> supportedOptions() {
        return SocketHandle.ListenerOptions.ALL;
    }

    @Override
    public void close() throws IOException {
        socket.close();
    }

    public boolean isBound() {
        return address != null;
    }

    public boolean isClosed() {
        return socket.isClosed();
    }

    @Override
    public String toString() {
        return address == null
                ? "ServerSocket[unbound]"
                : "ServerSocket[addr=" + address + ",localport=" + localPort + "]";
    }
}
