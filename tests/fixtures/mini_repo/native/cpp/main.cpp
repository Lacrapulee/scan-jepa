#include <vector>
#include "util.h"
#include "missing_config.h"

// Un autre helper static : ne doit pas être confondu avec celui de util.c
static int helper(int x) { return x; }

namespace app {

class Loader {
public:
    int load() { return this->parse(); }
    int parse();
};

int Loader::parse() {
    const char* path = "../../tests/files/bad.xz";
    return compute(helper(1));
}

int run() {
    Loader l;
    return l.load();
}

}  // namespace app

int main() {
    return app::run();
}
