// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "TocoloLight",
    products: [.library(name: "TocoloLight", targets: ["TocoloLight"])],
    targets: [
        .systemLibrary(name: "CTocoloLight"),
        .target(name: "TocoloLight", dependencies: ["CTocoloLight"]),
        .testTarget(name: "TocoloLightTests", dependencies: ["TocoloLight"]),
    ]
)
