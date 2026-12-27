package java.net;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.util.Objects;
import java.util.Set;
import java.util.concurrent.locks.ReentrantLock;

import brolga.internal.NativeSockets;

/**
 * A TCP connection. The system's socket is opened by the first method that needs it, so that
 * making a {@code Socket} cannot fail.
 */
public class Socket implements java.io.Closeable {
    private final SocketHandle socket;
    /** One connect at a time: another waits here, however long, and no interrupt ends that. */
    private final ReentrantLock connecting = new ReentrantLock();
    private boolean bound;
    private boolean connected;
    private boolean inputShutdown;
    private boolean outputShutdown;
    private InetAddress remote;
    private int remotePort;
    private InetAddress local;
    private int localPort;
    private int timeout;
    private InputStream input;
    private OutputStream output;

    public Socket() {
        socket = new SocketHandle();
    }

    public Socket(String host, int port) throws UnknownHostException, IOException {
        this();
        InetSocketAddress to = named(host, port);
        try {
            open(to, 0);
        } catch (Throwable failed) {
            socket.close();
            throw failed;
        }
    }

    public Socket(String host, int port, InetAddress localAddr, int localPort) throws IOException {
        this();
        InetSocketAddress to = named(host, port);
        InetSocketAddress from = new InetSocketAddress(localAddr, localPort);
        try {
            take(from);
            open(to, 0);
        } catch (Throwable failed) {
            socket.close();
            throw failed;
        }
    }

    /**
     * The host's address with the port. The lookup comes before a bad port is rejected (probe
     * `SocketHostLookupProbe`). A host with no address stays unresolved, so that {@link #open}
     * reports it after the local end is bound (probe `SocketHostProbe`, "unknown, foreign local").
     */
    private static InetSocketAddress named(String host, int port) {
        InetAddress address;
        try {
            // For a null host this is the loopback address, as the constructors document.
            address = InetAddress.getByName(host);
        } catch (UnknownHostException unknown) {
            return InetSocketAddress.createUnresolved(host, port);
        }
        return new InetSocketAddress(address, port);
    }

    public Socket(InetAddress address, int port) throws IOException {
        this();
        InetSocketAddress to = new InetSocketAddress(Objects.requireNonNull(address), port);
        try {
            open(to, 0);
        } catch (Throwable failed) {
            socket.close();
            throw failed;
        }
    }

    public Socket(InetAddress address, int port, InetAddress localAddr, int localPort)
            throws IOException {
        this();
        InetSocketAddress to = new InetSocketAddress(Objects.requireNonNull(address), port);
        InetSocketAddress from = new InetSocketAddress(localAddr, localPort);
        try {
            take(from);
            open(to, 0);
        } catch (Throwable failed) {
            socket.close();
            throw failed;
        }
    }

    /** Shares the accepted handle's owner until construction finishes or cleanup closes it. */
    Socket(SocketHandle socket, InetAddress remote, int remotePort) throws SocketException {
        this.socket = socket;
        try {
            this.remote = remote;
            this.remotePort = remotePort;
            connected = true;
            bound = true;
            readLocalName();
        } catch (Throwable failed) {
            socket.closeAfterFailure(failed);
            throw failed;
        }
    }

    private void readLocalName() throws SocketException {
        byte[] address = new byte[Inet6Address.BYTES];
        int[] out = new int[3];
        socket.localName(address, out);
        local = SocketHandle.address(address, out);
        localPort = out[1];
    }

    public void bind(SocketAddress bindpoint) throws IOException {
        socket.ensureOpen();
        if (bound) {
            throw new SocketException("Already bound");
        }
        take(SocketHandle.localEnd(bindpoint));
    }

    private void take(InetSocketAddress at) throws SocketException {
        socket.bind(at);
        bound = true;
        readLocalName();
    }

    public void connect(SocketAddress endpoint) throws IOException {
        connect(endpoint, 0);
    }

    public void connect(SocketAddress endpoint, int timeout) throws IOException {
        if (endpoint == null) {
            throw new IllegalArgumentException("connect: The address can't be null");
        }
        if (timeout < 0) {
            throw new IllegalArgumentException("connect: timeout can't be negative");
        }
        socket.ensureOpen();
        if (connected) {
            throw new SocketException("Already connected");
        }
        if (!(endpoint instanceof InetSocketAddress to)) {
            throw new IllegalArgumentException("Unsupported address type");
        }
        connecting.lock();
        try {
            socket.ensureOpen();
            if (connected) {
                // A connect that fails closes the socket, also the one an earlier call connected.
                socket.close();
                throw new SocketException("Already connected");
            }
            open(to, timeout);
        } finally {
            connecting.unlock();
        }
    }

    /** Connects a socket that is open and unconnected, and closes it if that fails. */
    private void open(InetSocketAddress to, int timeout) throws IOException {
        if (to.isUnresolved()) {
            socket.close();
            throw new UnknownHostException(to.getHostString());
        }
        InetAddress target = to.getAddress();
        try {
            if (target.isAnyLocalAddress()) {
                // The wildcard address stands for the machine's own, whose lookup the time limit
                // does not count (probe `Wild`).
                target = InetAddress.getLocalHost();
            }
            socket.connect(target, to.getPort(), timeout);
        } catch (IOException failed) {
            socket.close();
            throw failed;
        }
        connected = true;
        bound = true;
        remote = target;
        remotePort = to.getPort();
        readLocalName();
    }

    public InetAddress getInetAddress() {
        return connected ? remote : null;
    }

    public InetAddress getLocalAddress() {
        if (!bound || socket.isClosed() || local.isAnyLocalAddress()) {
            return InetAddress.anyLocal();
        }
        // A new object each time, so a name one caller looks up stays its own (probe `Local`).
        return local.copy();
    }

    public int getPort() {
        return connected ? remotePort : 0;
    }

    public int getLocalPort() {
        return bound ? localPort : -1;
    }

    public SocketAddress getRemoteSocketAddress() {
        return connected ? new InetSocketAddress(remote, remotePort) : null;
    }

    public SocketAddress getLocalSocketAddress() {
        return bound ? new InetSocketAddress(getLocalAddress(), localPort) : null;
    }

    public InputStream getInputStream() throws IOException {
        ensureConnected();
        if (inputShutdown) {
            throw new SocketException("Socket input is shutdown");
        }
        if (input == null) {
            input = new Input();
        }
        return input;
    }

    public OutputStream getOutputStream() throws IOException {
        ensureConnected();
        if (outputShutdown) {
            throw new SocketException("Socket output is shutdown");
        }
        if (output == null) {
            output = new Output();
        }
        return output;
    }

    private void ensureConnected() throws SocketException {
        socket.ensureOpen();
        if (!connected) {
            throw new SocketException("Socket is not connected");
        }
    }

    public void setSoTimeout(int timeout) throws SocketException {
        socket.ensureOpen();
        if (timeout < 0) {
            throw new IllegalArgumentException("timeout can't be negative");
        }
        this.timeout = timeout;
    }

    public int getSoTimeout() throws SocketException {
        socket.ensureOpen();
        return timeout;
    }

    public void setSoLinger(boolean on, int linger) throws SocketException {
        socket.ensureOpen();
        if (on && linger < 0) {
            throw new IllegalArgumentException("invalid value for SO_LINGER");
        }
        int seconds = on ? Math.min(linger, SocketHandle.LONGEST_LINGER) : -1;
        socket.setOption(NativeSockets.LINGER, seconds);
    }

    public int getSoLinger() throws SocketException {
        return socket.option(NativeSockets.LINGER);
    }

    private void set(int option, boolean on) throws SocketException {
        socket.setOption(option, on ? 1 : 0);
    }

    public void setTcpNoDelay(boolean on) throws SocketException {
        set(NativeSockets.NO_DELAY, on);
    }

    public boolean getTcpNoDelay() throws SocketException {
        return socket.option(NativeSockets.NO_DELAY) != 0;
    }

    public void setKeepAlive(boolean on) throws SocketException {
        set(NativeSockets.KEEP_ALIVE, on);
    }

    public boolean getKeepAlive() throws SocketException {
        return socket.option(NativeSockets.KEEP_ALIVE) != 0;
    }

    public void setReuseAddress(boolean on) throws SocketException {
        set(NativeSockets.REUSE_ADDRESS, on);
    }

    public boolean getReuseAddress() throws SocketException {
        return socket.option(NativeSockets.REUSE_ADDRESS) != 0;
    }

    public void setOOBInline(boolean on) throws SocketException {
        set(NativeSockets.OOB_INLINE, on);
    }

    public boolean getOOBInline() throws SocketException {
        return socket.option(NativeSockets.OOB_INLINE) != 0;
    }

    /** The size is looked at before whether the socket is closed (probe `Options`). */
    public void setSendBufferSize(int size) throws SocketException {
        if (size <= 0) {
            throw new IllegalArgumentException("negative send size");
        }
        socket.setOption(NativeSockets.SEND_BUFFER, size);
    }

    public int getSendBufferSize() throws SocketException {
        return socket.option(NativeSockets.SEND_BUFFER);
    }

    public void setReceiveBufferSize(int size) throws SocketException {
        if (size <= 0) {
            throw new IllegalArgumentException("invalid receive size");
        }
        socket.setOption(NativeSockets.RECEIVE_BUFFER, size);
    }

    public int getReceiveBufferSize() throws SocketException {
        return socket.option(NativeSockets.RECEIVE_BUFFER);
    }

    public void setTrafficClass(int tc) throws SocketException {
        if (tc < 0 || tc > 255) {
            throw new IllegalArgumentException("tc is not in range 0 -- 255");
        }
        socket.setOption(NativeSockets.TRAFFIC_CLASS, tc);
    }

    public int getTrafficClass() throws SocketException {
        socket.ensureReadable();
        return socket.option(NativeSockets.TRAFFIC_CLASS);
    }

    /** A hint for a choice between protocols, and there is only TCP. */
    public void setPerformancePreferences(int connectionTime, int latency, int bandwidth) {}

    public <T> Socket setOption(SocketOption<T> name, T value) throws IOException {
        socket.setOption(SocketHandle.ConnectionOptions.ALL, name, value);
        return this;
    }

    public <T> T getOption(SocketOption<T> name) throws IOException {
        return socket.option(SocketHandle.ConnectionOptions.ALL, name);
    }

    public Set<SocketOption<?>> supportedOptions() {
        return SocketHandle.ConnectionOptions.ALL;
    }

    public void sendUrgentData(int data) throws IOException {
        socket.ensureReadable();
        if (!connected) {
            throw new SocketException("Not connected");
        }
        socket.urgent((byte) data);
    }

    public void shutdownInput() throws IOException {
        ensureConnected();
        if (inputShutdown) {
            throw new SocketException("Socket input is already shutdown");
        }
        socket.shutdown(false);
        inputShutdown = true;
    }

    public void shutdownOutput() throws IOException {
        ensureConnected();
        if (outputShutdown) {
            throw new SocketException("Socket output is already shutdown");
        }
        socket.shutdown(true);
        outputShutdown = true;
    }

    public boolean isInputShutdown() {
        return inputShutdown;
    }

    public boolean isOutputShutdown() {
        return outputShutdown;
    }

    @Override
    public void close() throws IOException {
        socket.close();
    }

    public boolean isConnected() {
        return connected;
    }

    public boolean isBound() {
        return bound;
    }

    public boolean isClosed() {
        return socket.isClosed();
    }

    @Override
    public String toString() {
        return connected
                ? "Socket[addr=" + remote + ",port=" + remotePort + ",localport=" + localPort + "]"
                : "Socket[unconnected]";
    }

    private final class Input extends InputStream {
        /** Set by the end of the stream, which reads go on reporting after a close. */
        private boolean ended;

        /** Set by a connection that was reset, which reads go on reporting. */
        private boolean reset;

        @Override
        public int read() throws IOException {
            byte[] one = new byte[1];
            return read(one, 0, 1) < 0 ? -1 : one[0] & 0xff;
        }

        @Override
        public int read(byte[] b, int off, int len) throws IOException {
            Objects.checkFromIndexSize(off, len, b.length);
            if (len == 0) {
                return 0;
            }
            if (ended) {
                return -1;
            }
            socket.ensureReadable();
            if (reset) {
                throw new SocketException("Connection reset");
            }
            if (inputShutdown) {
                return -1;
            }
            int count = socket.read(b, off, len, timeout);
            if (count == -NativeSockets.ECONNRESET) {
                reset = true;
                throw new SocketException("Connection reset");
            }
            if (count < 0) {
                throw socket.failure(count, "Read timed out");
            }
            if (count == 0) {
                // A shutdown of this side ends the wait too, and is not the peer's end.
                ended = !inputShutdown;
                return -1;
            }
            return count;
        }

        @Override
        public int available() throws IOException {
            socket.ensureReadable();
            return ended || reset || inputShutdown ? 0 : socket.available();
        }

        @Override
        public void close() throws IOException {
            Socket.this.close();
        }
    }

    private final class Output extends OutputStream {
        @Override
        public void write(int b) throws IOException {
            write(new byte[] {(byte) b}, 0, 1);
        }

        @Override
        public void write(byte[] b, int off, int len) throws IOException {
            Objects.checkFromIndexSize(off, len, b.length);
            if (len == 0) {
                return;
            }
            socket.ensureReadable();
            socket.write(b, off, len);
        }

        @Override
        public void close() throws IOException {
            Socket.this.close();
        }
    }
}
