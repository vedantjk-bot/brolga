import java.net.InetAddress;
import java.net.UnknownHostException;

/** A name that the system knows and one that no resolver has, looked up as the system does. */
public class SocketLocalNames {
    static void show(String name) {
        try {
            System.out.println(name + " loopback " + InetAddress.getByName(name).isLoopbackAddress());
        } catch (UnknownHostException failed) {
            System.out.println(failed.getMessage());
        }
    }

    public static void main(String[] args) throws InterruptedException {
        show("localhost");
        show("nosuch.invalid");
        Thread other = new Thread(() -> show("other.invalid"));
        other.start();
        other.join();
    }
}
