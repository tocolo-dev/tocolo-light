// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Lexcount",
    products: [
        .library(name: "Lexcount", targets: ["Lexcount"]),
    ],
    targets: [
        .systemLibrary(name: "CLexcount"),
        .target(name: "Lexcount", dependencies: ["CLexcount"]),
    ]
)
