#include <dlfcn.h>
#include <stdio.h>

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        void *handle = dlopen(argv[i], RTLD_NOW | RTLD_LOCAL);
        printf("%s: %s\n", argv[i], handle ? "loaded" : dlerror());
        if (handle) dlclose(handle);
    }
}
