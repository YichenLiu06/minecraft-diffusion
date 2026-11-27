package com.villagedataset;

import java.nio.file.Path;

public record GenerationSettings(
    Path outputDirectory,
    int targetSamples,
    Dimensions captureSize,
    Dimensions probeSize,
    int cooldownTicks,
    Range chunkRange
) {
}