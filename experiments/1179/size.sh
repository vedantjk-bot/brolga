# Run from the repository root after cargo build --workspace, with JDK 25.
set -eu
work=$(mktemp -d)
echo "Output in $work"
printf '%s\n' 'class Hello { public static void main(String[] args) { System.out.println(42); } }' > "$work/Hello.java"
javac "$work/Hello.java"
build() {
    target/debug/brolgac -cp "$work" --main Hello -o "$work/hello"
    "$work/hello"
    wc -c "$work/hello"
    otool -L "$work/hello"
}
build
mv "$work/hello" "$work/baseline"
build
mv "$work/hello" "$work/control"
echo "class Dormant { Object tls() { return null; } }" > "$work/Dormant.java"
javac "$work/Dormant.java"
build
mv "$work/hello" "$work/plain"
printf '%s\n' 'class Dormant { Object tls() { return javax.net.ssl.SSLSocketFactory.getDefault(); } }' > "$work/Dormant.java"
javac "$work/Dormant.java"
build
for file in control plain hello; do
    echo "Bytes differing from baseline in $file"
    cmp -l "$work/baseline" "$work/$file" | wc -l
done
cmp "$work/plain" "$work/hello"
