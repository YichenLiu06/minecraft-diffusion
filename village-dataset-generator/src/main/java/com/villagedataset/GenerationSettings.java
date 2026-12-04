package com.villagedataset;

import java.io.File;
import java.nio.file.Path;

public record GenerationSettings(
    File outputDirectory,
    int targetSamples,
    Dimensions captureSize,
    Dimensions probeSize,
    int cooldownTicks,
    Range chunkRange
) {
}