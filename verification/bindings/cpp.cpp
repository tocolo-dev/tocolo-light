#include "lexcount.hpp"
#include <iostream>
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    try {
        auto c = lexcount::Counter::open(argv[1], argv[2]);
        std::cout << c.count_json(argv[3]);
    } catch (const lexcount::Error &error) {
        std::cerr << error.what();
        return 42;
    }
}
