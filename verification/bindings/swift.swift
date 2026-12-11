import Foundation
import Lexcount

let args = CommandLine.arguments
do {
    let counter = try Counter(model: args[1], cache: args[2])
    print(try counter.countJson(args[3]))
} catch {
    FileHandle.standardError.write(Data(String(describing: error).utf8))
    exit(42)
}
