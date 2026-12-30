// swift-tools-version: 6.2

import PackageDescription

let package = Package(
    name: "CotabbyInference",
    platforms: [.macOS(.v14)],
    products: [
        .library(
            name: "CotabbyInference",
            targets: ["CotabbyInferenceEngine"]
        ),
    ],
    targets: [
        .binaryTarget(
            name: "llama-cpp",
            url: "https://github.com/ggml-org/llama.cpp/releases/download/b13808/llama-b13808-xcframework.zip",
            checksum: "fac3002e4a617f879478f0cd971ccd41ca360709219239fa319508d2318f4062"
        ),
        .target(
            name: "CotabbyInferenceEngine",
            dependencies: ["llama-cpp"],
            path: "Sources/CotabbyInferenceEngine",
            publicHeadersPath: "include",
            cxxSettings: [
                .unsafeFlags(["-std=c++17"]),
            ]
        ),
        .testTarget(
            name: "CotabbyInferenceTests",
            dependencies: ["CotabbyInferenceEngine"],
            swiftSettings: [
                .interoperabilityMode(.Cxx),
            ]
        ),
    ]
)
