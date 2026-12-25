import java.net.InetAddress;
import java.net.UnknownHostException;

/** Looks up a name that not every locale can write. */
public class SocketNameOutsideLocale {
    public static void main(String[] args) {
        try {
            System.out.println(InetAddress.getByName("\u00e9.invalid").getHostAddress());
        } catch (UnknownHostException expected) {
            System.out.println("unknown host");
        }
    }
}
