"""Run python3 probe.py on an Apple silicon Mac with Homebrew openssl@4."""
import http.server
import os
from pathlib import Path
import socket
import ssl
import stat
import subprocess
import tempfile
import threading

here = Path(__file__).resolve().parent
prefix = Path("/opt/homebrew")
formula = prefix / "opt/openssl@4"
openssl = formula / "bin/openssl"
requests = []


class Counter(http.server.BaseHTTPRequestHandler):
    def respond(self):
        requests.append(self.path.split("/")[1])
        self.send_error(404)

    do_GET = do_POST = respond

    def log_message(self, *args):
        pass


def run(*args, **kwargs):
    subprocess.run(args, check=True, timeout=60, **kwargs)


def serve():
    while True:
        client, _ = listener.accept()
        with client:
            try:
                client.settimeout(5)
                with context.wrap_socket(client, server_side=True) as channel:
                    channel.recv(1)
            except OSError:
                pass


run("sw_vers", "-productVersion")
for path in [prefix, prefix / "opt", prefix / "Cellar", formula, formula.resolve(),
             formula / "lib", formula / "lib/libssl.4.dylib"]:
    if path.exists():
        print(path, stat.filemode(path.stat().st_mode), path.stat().st_uid == os.getuid(),
              path.group(), "writable:", os.access(path, os.W_OK))
with tempfile.TemporaryDirectory() as build:
    loader = Path(build) / "load"
    run("clang", here / "load.c", "-o", loader)
    for major in (4, 3):
        for directory in ("/usr/lib", f"/opt/homebrew/opt/openssl@{major}/lib"):
            for lib in ("crypto", "ssl"):
                run(loader, Path(directory) / f"lib{lib}.{major}.dylib")
run("otool", "-L", formula / "lib/libssl.4.dylib")
run(openssl, "version", "-d")
with tempfile.TemporaryDirectory() as tmp:
    os.chdir(tmp)
    server = http.server.HTTPServer(("127.0.0.1", 0), Counter)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    run(openssl, "req", "-new", "-x509", "-newkey", "rsa:2048", "-nodes",
        "-subj", "/CN=Probe Root", "-days", "2", "-out", "root.pem",
        "-keyout", "root.key", "-addext", "basicConstraints=critical,CA:TRUE",
        "-addext", "keyUsage=critical,keyCertSign,cRLSign", stderr=subprocess.DEVNULL)
    run(openssl, "req", "-new", "-newkey", "rsa:2048", "-nodes", "-subj", "/CN=localhost",
        "-out", "leaf.csr", "-keyout", "leaf.key", stderr=subprocess.DEVNULL)
    Path("ext").write_text("subjectAltName=DNS:localhost\nextendedKeyUsage=serverAuth\n"
                           f"authorityInfoAccess=OCSP;URI:{url}/ocsp\n"
                           f"crlDistributionPoints=URI:{url}/crl\n")
    run(openssl, "x509", "-req", "-in", "leaf.csr", "-CA", "root.pem", "-CAkey", "root.key",
        "-days", "1", "-extfile", "ext", "-out", "leaf.pem")
    for name in ("root", "leaf"):
        run(openssl, "x509", "-in", name + ".pem", "-outform", "DER", "-out", name + ".der")
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = str(listener.getsockname()[1])
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain("leaf.pem", "leaf.key")
    threading.Thread(target=serve, daemon=True).start()
    run("curl", "--disable", "--noproxy", "*", "-s", url + "/control", "-o", "/dev/null")
    print("control", requests)
    requests.clear()
    for custom in (False, True):
        env = os.environ.copy()
        for key in ("SSL_CERT_FILE", "SSL_CERT_DIR"):
            env.pop(key, None)
        if custom:
            env["SSL_CERT_FILE"] = str(Path("root.pem").resolve())
        result = subprocess.run([openssl, "s_client", "-connect", "127.0.0.1:" + port,
                                 "-verify_return_error", "-verify_hostname", "localhost",
                                 "-brief", "-tls1_3"], input=b"", timeout=15, env=env)
        print("OpenSSL custom anchor:", custom, "exit:", result.returncode, "requests:", requests)
    requests.clear()
    run("swiftc", here / "apple.swift", "-o", "apple")
    run("./apple", port)
    print("Apple requests:", requests)
