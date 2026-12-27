# 0182: Sockets wait in one poller, and regular files stay direct calls

- Status: adopted by the owner on 2026-12-23
- Date: 2026-12-23
- Issue: #163

## Decision

- **One wait.** In a program with threads, a thread that would block on a socket parks in the scheduler. When no thread can run, the runtime sleeps on one readiness descriptor (`epoll` on Linux, `kqueue` on macOS) until an operation makes progress, a timer runs out or a signal arrives. Every operation is tried first, and only one that has to wait is registered.
- **Helper threads** make the calls that have no readiness form: a name lookup, a close with a positive linger, the opening of a FIFO. A helper runs no Java code and touches no Java heap.
- **Regular files stay direct calls** on the thread that runs Java. This changes decision 0090, which gave them to a helper.
- **The soft limit on open files** is raised to the hard limit when a program starts (on macOS to 1,048,576 at most), as before this work. The first socket finds it raised.
- **On macOS** sockets and name lookups work as on Linux. What `setSoLinger` is given counts as hundredths of a second there, and a buffer gets at most four fifths of what the system allows. Both are what a JVM on macOS does (measured on a Mac with `tests/probes/SocketLimitsProbe.java`).
- **`com.sun.net.httpserver`** wasn't part of this work, as an API of the JDK and not of Java SE. The owner reversed that on 2026-12-25 (#796). The library has its `HttpServer`, written from the API documentation, RFC 9110 and RFC 9112 over `ServerSocket`. It refuses requests that RFC 9112 calls invalid, and it limits the time and the memory that a client can take. What a client can make the server hold is bounded whatever state a request is in, at most twice the connection limit in places. A task that the program's executor drops is found by a collection. The server causes one when places run out, at most once a second and only for a task that has not begun for a second. `HttpsServer` waits for TLS (#798), and `SimpleFileServer` is not written.
- **After a connection to the wildcard address** (`0.0.0.0` or `::`), `getInetAddress` has no host name. The JVM gives the machine's own name.
- **Every program carries 520 bytes of strings** from the socket code, because the runtime is one codegen unit. Its machine code doesn't change, except for 656 bytes in a program with threads.
- **A socket that is dropped without `close`** stays open until the program ends, until the collector can run an action (#127).

## Evidence

- A cached 4 KiB read takes 0.2 µs as a direct call and 3.8 µs through a helper (i9-13900HX, medians of 7 runs).
- OpenJDK 25.0.5.1 raises the limit on open files: with a soft limit of 256 it held 2,000 sockets, and with `-XX:-MaxFDLimit` it failed at 250.
- On OpenJDK the peer of a dropped socket reads the end of the stream once the collector has run.
- Of the 40 library jars of the demand run, 3 use `Socket` or `ServerSocket`.

## What is given up

- A file on a mount that no longer answers holds every thread, and a stop signal then doesn't run the shutdown hooks. On the JVM the other threads and the hooks go on. The reviewer of the design would have kept the helper for this reason. The status page lists the difference.
- A server that forgets to close its sockets runs out of descriptors, where the JVM's collector may close them.

## What would reopen it

- Files: a program that has to keep serving while a mount is stalled, or a way to tell a cached read from one that waits.
- Collections of the HTTP server: programs that see them without dropping tasks, or a dropped task whose client must be answered without one.
- The other points: the issues named above.
