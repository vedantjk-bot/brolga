package brolga.internal;

/**
 * Socket calls for {@code java.net}. A socket is named by a handle, which goes stale at its
 * {@link #close}. A failed call returns a negated Linux {@code errno}, or one of {@link #CLOSED},
 * {@link #TIMED_OUT} and {@link #INTERRUPTED}.
 *
 * <p>An address is the 4 or 16 bytes of the array; {@code out} receives how many of the 16 are
 * used, the port and the scope id. A call that can wait takes its time limit in milliseconds, 0
 * for none, and whether a virtual thread makes it, which alone an interrupt ends.
 */
public final class NativeSockets {
    public static final int CLOSED = -10001;
    public static final int TIMED_OUT = -10002;
    public static final int INTERRUPTED = -10003;

    /** The {@code errno} values the library tells apart. */
    public static final int EINVAL = 22;
    public static final int EADDRNOTAVAIL = 99;
    public static final int ECONNRESET = 104;
    public static final int ETIMEDOUT = 110;
    public static final int ECONNREFUSED = 111;
    public static final int EHOSTUNREACH = 113;

    public static final int REUSE_ADDRESS = 1;
    public static final int NO_DELAY = 2;
    public static final int KEEP_ALIVE = 3;
    /** Seconds, or -1 for a close that does not wait. */
    public static final int LINGER = 4;
    public static final int REUSE_PORT = 5;
    public static final int OOB_INLINE = 6;
    public static final int SEND_BUFFER = 7;
    public static final int RECEIVE_BUFFER = 8;
    public static final int TRAFFIC_CLASS = 9;
    /** {@link #getOption} gives a failure's code added to this. */
    public static final long OPTION_FAILED = -1_000_000L;

    public static native long open(boolean ipv4Only);

    public static native int bind(long socket, byte[] address, int port, int scope);

    public static native int listen(long socket, int backlog);

    public static native long accept(
            long socket, int timeout, boolean virtual, byte[] address, int[] out);

    public static native int connect(
            long socket, byte[] address, int port, int scope, int timeout, boolean virtual);

    /** How many bytes were read, 0 at the end of the stream. {@code length} is not 0. */
    public static native int read(
            long socket, byte[] buffer, int offset, int length, int timeout, boolean virtual);

    /** Writes every byte and returns 0. */
    public static native int write(
            long socket, byte[] buffer, int offset, int length, boolean virtual);

    /** Sends the one byte of {@code data} as TCP urgent data and returns 0. */
    public static native int urgent(long socket, byte[] data, boolean virtual);

    /** Ends the receiving side of the connection, or with {@code output} the sending side. */
    public static native int shutdown(long socket, boolean output);

    public static native int available(long socket);

    /** Returns -ENOMEM when no thread could be had for a close that lingers. */
    public static native int close(long socket);

    /** The address of this end, or with {@code peer} of the other. */
    public static native int name(long socket, boolean peer, byte[] address, int[] out);

    public static native int setOption(long socket, int option, int value);

    public static native long getOption(long socket, int option);

    private NativeSockets() {}
}
