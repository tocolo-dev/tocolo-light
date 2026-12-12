#include "tocolo.hpp"
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    try {
        auto c = tocolo::Counter::open(argv[1], argv[2]);
        std::cout << c.count_json(argv[3]);
    } catch (const tocolo::Error &error) {
        std::cerr << error.what();
        return 42;
    }
}
