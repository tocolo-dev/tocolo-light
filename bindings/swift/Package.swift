// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Tocolo",
    products: [
        .library(name: "Tocolo", targets: ["Tocolo"]),
    ],
    targets: [
        .systemLibrary(name: "CTocolo"),
        .target(name: "Tocolo", dependencies: ["CTocolo"]),
    ]
)
