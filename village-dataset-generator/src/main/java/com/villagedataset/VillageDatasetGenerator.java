package com.villagedataset;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.phys.AABB;

import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.nio.file.Files;
import java.util.HashSet;
import java.util.Set;
import java.util.concurrent.ThreadLocalRandom;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;

import com.sk89q.worldedit.WorldEditException;
import com.sk89q.worldedit.extent.clipboard.BlockArrayClipboard;
import com.sk89q.worldedit.extent.clipboard.io.BuiltInClipboardFormat;
import com.sk89q.worldedit.extent.clipboard.io.ClipboardWriter;
import com.sk89q.worldedit.math.BlockVector3;
import com.sk89q.worldedit.regions.CuboidRegion;

public class VillageDatasetGenerator implements ModInitializer {
    public static final String MOD_ID = "village-dataset-generator";
    public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

    private static final int SAMPLE_COUNT = 5000;

    private static final int OUTPUT_SIZE_X = 64;
    private static final int OUTPUT_SIZE_Y = 64;
    private static final int OUTPUT_SIZE_Z = 64;

    // Larger horizontal area used to find and reset the whole village.
    private static final int PROBE_SIZE_X = 128;
    private static final int PROBE_SIZE_Y = OUTPUT_SIZE_Y;
    private static final int PROBE_SIZE_Z = 128;

    private static final int MIN_Y = -64;
    private static final int BASE_MIN_X = -64;
    private static final int BASE_MIN_Z = -64;

    private static final int CHUNK_RANGE = 100;

    private static final class ChangedBoundsXZ {
        private int minX = Integer.MAX_VALUE;
        private int maxX = Integer.MIN_VALUE;
        private int minZ = Integer.MAX_VALUE;
        private int maxZ = Integer.MIN_VALUE;

        private void include(int x, int z) {
            minX = Math.min(minX, x);
            maxX = Math.max(maxX, x);
            minZ = Math.min(minZ, z);
            maxZ = Math.max(maxZ, z);
        }

        private boolean isEmpty() {
            return minX == Integer.MAX_VALUE;
        }

        private int width() {
            return maxX - minX + 1;
        }

        private int depth() {
            return maxZ - minZ + 1;
        }
    }

    private static ChangedBoundsXZ findChangedBounds(
            ServerLevel level,
            int probeMinX,
            int probeMinZ,
            BlockState[] flatBaselineByY
    ) {
        ChangedBoundsXZ bounds = new ChangedBoundsXZ();
        BlockPos.MutableBlockPos pos = new BlockPos.MutableBlockPos();

        for (int x = probeMinX; x < probeMinX + PROBE_SIZE_X; x++) {
            for (int y = MIN_Y; y < MIN_Y + PROBE_SIZE_Y; y++) {
                BlockState baselineState = flatBaselineByY[y - MIN_Y];

                for (int z = probeMinZ; z < probeMinZ + PROBE_SIZE_Z; z++) {
                    BlockState currentState = level.getBlockState(pos.set(x, y, z));

                    // This comparison assumes the flat-world block layers
                    // are the same at every X/Z position.
                    if (!currentState.equals(baselineState)) {
                        bounds.include(x, z);
                    }
                }
            }
        }

        return bounds;
    }

    private static void discardEntities(
            ServerLevel level,
            int minX, int minY, int minZ,
            int sizeX, int sizeY, int sizeZ
    ) {
        AABB box = new AABB(
            minX, minY, minZ,
            minX + sizeX, minY + sizeY, minZ + sizeZ
        );

        for (Entity entity : level.getEntitiesOfClass(
                Entity.class,
                box,
                e -> e instanceof Mob || e instanceof ItemEntity
        )) {
            entity.discard();
        }
    }

    private static int generateVillageDataset(
            CommandContext<CommandSourceStack> context
    ) throws CommandSyntaxException {
        CommandSourceStack source = context.getSource();
        CommandDispatcher<CommandSourceStack> dispatcher = source.dispatcher();
        ServerLevel level = source.getLevel();

        try {
            String outputDir = StringArgumentType.getString(context, "output_path");
            Files.createDirectories(new File(outputDir).toPath());

            // Save a clean superflat probe area. It is pasted at each randomized
            // position after capture to reset the whole area.
            BlockVector3 baseMin = BlockVector3.at(BASE_MIN_X, MIN_Y, BASE_MIN_Z);
            BlockVector3 baseMax = BlockVector3.at(
                BASE_MIN_X + PROBE_SIZE_X - 1,
                MIN_Y + PROBE_SIZE_Y - 1,
                BASE_MIN_Z + PROBE_SIZE_Z - 1
            );

            BlockArrayClipboard savedProbeClipboard =
                new BlockArrayClipboard(new CuboidRegion(baseMin, baseMax));
            SchematicUtils.copyRegion(level, savedProbeClipboard);

            // On a superflat world, the original block at each Y is the same
            // across X/Z, so one clean column is enough for the comparison.
            BlockState[] flatBaselineByY = new BlockState[PROBE_SIZE_Y];
            BlockPos.MutableBlockPos baselinePos =
                new BlockPos.MutableBlockPos(BASE_MIN_X, MIN_Y, BASE_MIN_Z);

            for (int dy = 0; dy < PROBE_SIZE_Y; dy++) {
                flatBaselineByY[dy] = level.getBlockState(
                    baselinePos.set(BASE_MIN_X, MIN_Y + dy, BASE_MIN_Z)
                );
            }

            ThreadLocalRandom random = ThreadLocalRandom.current();
            Set<Long> usedChunks = new HashSet<>();
            int samplesWritten = 0;

            // This range provides 16 distinct chunk positions.
            while (samplesWritten < SAMPLE_COUNT && usedChunks.size() < CHUNK_RANGE * CHUNK_RANGE) {
                int chunkX;
                int chunkZ;
                long key;

                do {
                    chunkX = random.nextInt(-CHUNK_RANGE/2, CHUNK_RANGE/2);
                    chunkZ = random.nextInt(-CHUNK_RANGE/2, CHUNK_RANGE/2);
                    key = (((long) chunkX) << 32)
                        | (chunkZ & 0xffffffffL);
                } while (!usedChunks.add(key));

                int placeX = chunkX * 16 + 8;
                int placeZ = chunkZ * 16 + 8;

                int probeMinX = placeX - PROBE_SIZE_X / 2;
                int probeMinZ = placeZ - PROBE_SIZE_Z / 2;

                int probeMaxX = probeMinX + PROBE_SIZE_X - 1;
                int probeMaxZ = probeMinZ + PROBE_SIZE_Z - 1;

                //Load chunk
                for (int cx = Math.floorDiv(probeMinX, 16);
                    cx <= Math.floorDiv(probeMaxX, 16); cx++) {
                    for (int cz = Math.floorDiv(probeMinZ, 16);
                        cz <= Math.floorDiv(probeMaxZ, 16); cz++) {
                        level.getChunkSource().getChunk(cx, cz, ChunkStatus.FULL, true);
                    }
                }

                BlockVector3 probeMin = BlockVector3.at(probeMinX, MIN_Y, probeMinZ);

                long generationStart = System.nanoTime();
                BlockArrayClipboard generatedClipboard = null;

                try {
                    dispatcher.execute(
                        "place structure minecraft:village_plains "
                            + placeX + " 64 " + placeZ,
                        source
                    );

                    ChangedBoundsXZ bounds = findChangedBounds(
                        level, probeMinX, probeMinZ, flatBaselineByY
                    );

                    if (bounds.isEmpty()) {
                        LOGGER.warn(
                            "No changed blocks detected at {}, {}; skipping",
                            placeX, placeZ
                        );
                    } else if (bounds.width() > OUTPUT_SIZE_X
                            || bounds.depth() > OUTPUT_SIZE_Z) {
                        LOGGER.warn(
                            "Village at {}, {} is too large for a 64x64 capture "
                                + "({}x{}); skipping",
                            placeX, placeZ, bounds.width(), bounds.depth()
                        );
                    } else {
                        int captureMinX = Math.floorDiv(
                            bounds.minX + bounds.maxX - (OUTPUT_SIZE_X - 1),
                            2
                        );
                        int captureMinZ = Math.floorDiv(
                            bounds.minZ + bounds.maxZ - (OUTPUT_SIZE_Z - 1),
                            2
                        );

                        boolean captureInsideProbe =
                            captureMinX >= probeMinX
                            && captureMinZ >= probeMinZ
                            && captureMinX + OUTPUT_SIZE_X - 1 <= probeMaxX
                            && captureMinZ + OUTPUT_SIZE_Z - 1 <= probeMaxZ;

                        if (!captureInsideProbe) {
                            LOGGER.warn(
                                "Centered 64x64 capture at {}, {} would exceed "
                                    + "the probe area; skipping",
                                placeX, placeZ
                            );
                        } else {
                            BlockVector3 captureMin =
                                BlockVector3.at(captureMinX, MIN_Y, captureMinZ);
                            BlockVector3 captureMax = BlockVector3.at(
                                captureMinX + OUTPUT_SIZE_X - 1,
                                MIN_Y + OUTPUT_SIZE_Y - 1,
                                captureMinZ + OUTPUT_SIZE_Z - 1
                            );

                            generatedClipboard = new BlockArrayClipboard(
                                new CuboidRegion(captureMin, captureMax)
                            );
                            SchematicUtils.copyRegion(level, generatedClipboard);
                        }
                    }
                } finally {
                    // Restore the entire probe, not just the saved 64x64 output.
                    SchematicUtils.pasteRegion(level, savedProbeClipboard, probeMin);
                    discardEntities(
                        level,
                        probeMinX, MIN_Y, probeMinZ,
                        PROBE_SIZE_X, PROBE_SIZE_Y, PROBE_SIZE_Z
                    );
                }

                LOGGER.info(
                    "Processed placement at {}, {} in {} ms",
                    placeX,
                    placeZ,
                    (System.nanoTime() - generationStart) / 1_000_000
                );

                if (generatedClipboard == null) {
                    continue;
                }

                int sampleNumber = samplesWritten + 1;
                File file = new File(
                    outputDir,
                    "chunk_" + sampleNumber + ".schem"
                );

                long writeStart = System.nanoTime();
                try (ClipboardWriter writer =
                        BuiltInClipboardFormat.SPONGE_V3_SCHEMATIC
                            .getWriter(new FileOutputStream(file))) {
                    writer.write(generatedClipboard);
                }

                LOGGER.info(
                    "Wrote chunk {} in {} ms",
                    sampleNumber,
                    (System.nanoTime() - writeStart) / 1_000_000
                );

                samplesWritten++;
                source.sendSuccess(
                    () -> Component.literal("Saved capture " + sampleNumber),
                    false
                );
            }

            if (samplesWritten != SAMPLE_COUNT) {
                source.sendFailure(
                    Component.literal(
                        "Saved " + samplesWritten + " of "
                            + SAMPLE_COUNT + " captures. Some villages did not "
                            + "fit in the 64x64 output area."
                    )
                );
                return 0;
            }

            return 1;
        } catch (WorldEditException e) {
            LOGGER.error("WorldEdit failed while generating the dataset", e);
            source.sendFailure(
                Component.literal("WorldEdit failed: " + e.getMessage())
            );
            return 0;
        } catch (IOException e) {
            LOGGER.error("Failed to write the file", e);
            source.sendFailure(
                Component.literal("Could not write the file: " + e.getMessage())
            );
            return 0;
        }
    }

    @Override
    public void onInitialize() {
        CommandRegistrationCallback.EVENT.register(
            (dispatcher, registryAccess, environment) -> {
                dispatcher.register(
                    Commands.literal("generate")
                        .then(
                            Commands.argument(
                                "output_path",
                                StringArgumentType.string()
                            ).executes(
                                VillageDatasetGenerator::generateVillageDataset
                            )
                        )
                );
            }
        );

        LOGGER.info("Hello Fabric world!");
    }

    public static Identifier id(String path) {
        return Identifier.fromNamespaceAndPath(MOD_ID, path);
    }
}