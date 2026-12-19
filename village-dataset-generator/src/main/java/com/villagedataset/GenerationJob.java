package com.villagedataset;

import java.io.File;
import java.io.FileOutputStream;
import java.io.FileWriter;
import java.io.IOException;
import java.nio.ByteOrder;
import java.nio.file.Files;
import java.util.concurrent.ThreadLocalRandom;

import org.enginehub.linbus.stream.token.LinToken.Int;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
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

import net.minecraft.commands.CommandSourceStack;
import net.minecraft.core.BlockPos;
import net.minecraft.network.chat.Component;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.chunk.status.ChunkStatus;
import net.minecraft.world.phys.AABB;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.level.block.state.BlockState;

import java.nio.ByteOrder;
import java.nio.file.Path;
import org.jetbrains.bio.npy.NpyFile;

public class GenerationJob {
    private static final Logger LOGGER =
        LoggerFactory.getLogger(GenerationJob.class);
    public int jobIdCounter = 0;
    private GenerationSettings settings;
    private int[] candidates;
    private int nextCandidate;
    public BlockStateArrayMapper blockStateArrayMapper = new BlockStateArrayMapper();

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

    public GenerationJob(GenerationSettings settings) {
        this.settings = settings;
    }

    private int tryOneSample(
            CommandContext<CommandSourceStack> context
    ) {
        CommandSourceStack source = context.getSource();
        CommandDispatcher<CommandSourceStack> dispatcher = source.dispatcher();
        ServerLevel level = source.getLevel();

        int selected = ThreadLocalRandom.current().nextInt(nextCandidate, candidates.length);
        int candidate = candidates[selected];
        candidates[selected] = candidates[nextCandidate];
        candidates[nextCandidate++] = candidate;
        int minChunk = settings.chunkRange().minInclusive() / 2;
        int chunkX = minChunk + candidate / chunkWidth();
        int chunkZ = minChunk + candidate % chunkWidth();

        try {
            Files.createDirectories(settings.outputDirectory().toPath());

            Integer[][][] cleanProbe = blockStateArrayMapper.copyBlockStateArray(
                level,
                new BlockPos(0,-64,0),
                new BlockPos(settings.probeSize().x(), -64+settings.probeSize().y(), settings.probeSize().z())
            );

            // On a superflat world, the original block at each Y is the same
            // across X/Z, so one clean column is enough for the comparison.
            Integer[][][] cleanColumn = blockStateArrayMapper.copyBlockStateArray(
                level,
                new BlockPos(0, -64, 0),
                new BlockPos(1, -64 +settings.probeSize().y(), 1)
            );
            
            int placeX = chunkX * 16 + 8;
            int placeZ = chunkZ * 16 + 8;

            int probeMinX = placeX - settings.probeSize().x() / 2;
            int probeMinZ = placeZ - settings.probeSize().z() / 2;

            int probeMaxX = probeMinX + settings.probeSize().x();
            int probeMaxZ = probeMinZ + settings.probeSize().z();

            //Load chunk
            for (int cx = Math.floorDiv(probeMinX, 16);
                cx <= Math.floorDiv(probeMaxX, 16); cx++) {
                for (int cz = Math.floorDiv(probeMinZ, 16);
                    cz <= Math.floorDiv(probeMaxZ, 16); cz++) {
                    level.getChunkSource().getChunk(cx, cz, ChunkStatus.FULL, true);
                }
            }

            BlockPos probeMin = new BlockPos(probeMinX, -64, probeMinZ);

            long generationStart = System.nanoTime();
            Integer[][][] capture = null;

            try {
                dispatcher.execute(
                    "place structure minecraft:village_plains "
                        + placeX + " 64 " + placeZ,
                    source
                );

                int minChangedX = Integer.MAX_VALUE;
                int minChangedZ = Integer.MAX_VALUE;
                int maxChangedX = Integer.MIN_VALUE;
                int maxChangedZ = Integer.MIN_VALUE;

                for (int x = probeMinX; x < probeMaxX; x++) {
                    for (int z = probeMinZ; z < probeMaxZ; z++) {
                        boolean columnChanged = false;
                        Integer[][][] column = blockStateArrayMapper.copyBlockStateArray(
                            level,
                            new BlockPos(x, -64, z),
                            new BlockPos(x + 1, -64 + settings.probeSize().y(), z + 1)
                        );
                        if (!blockStateArrayMapper.isBlockStateArrayEqual(column, cleanColumn)) {
                            minChangedX = Math.min(minChangedX, x);
                            minChangedZ = Math.min(minChangedZ, z);
                            maxChangedX = Math.max(maxChangedX, x + 1);
                            maxChangedZ = Math.max(maxChangedZ, z + 1);
                        }
                    }
                }

                if (minChangedX > maxChangedX && minChangedZ > maxChangedZ) {
                    LOGGER.warn(
                        "No changes detected in the probe area after placing "
                            + "the village at " + placeX + ", " + placeZ
                    );
                } else if (maxChangedX - minChangedX > settings.captureSize().x() || maxChangedZ - minChangedZ > settings.captureSize().z()) {
                    LOGGER.warn(
                        "Village is too large for a 64x64 capture "
                    );
                } else {
                    int captureMinX = Math.floorDiv(
                        minChangedX + maxChangedX - settings.captureSize().x(),
                        2
                    );
                    int captureMinZ = Math.floorDiv(
                        minChangedZ + maxChangedZ - settings.captureSize().z(),
                        2
                    );

                    boolean captureInsideProbe =
                        captureMinX >= probeMinX
                        && captureMinZ >= probeMinZ
                        && captureMinX + settings.captureSize().x() <= probeMaxX
                        && captureMinZ + settings.captureSize().z() <= probeMaxZ;

                    if (!captureInsideProbe) {
                        LOGGER.warn(
                            "Centered " + settings.captureSize().x() + "x" + settings.captureSize().z() + " capture at {}, {} would exceed the probe area; skipping"
                        );
                    } else {
                        BlockPos captureMin = new BlockPos(captureMinX, -64, captureMinZ);
                        BlockPos captureMax = new BlockPos(
                            captureMinX + settings.captureSize().x(),
                            -64 + settings.captureSize().y(),
                            captureMinZ + settings.captureSize().z()
                        );

                        capture = blockStateArrayMapper.copyBlockStateArray(
                            level,
                            captureMin,
                            captureMax
                        );
                    }
                }
            } finally {
                // Restore the entire probe, not just the saved 64x64 output.
                blockStateArrayMapper.pasteBlockStateArray(
                    level,
                    new BlockPos(probeMinX, -64, probeMinZ),
                    new BlockPos(probeMaxX, -64 + settings.probeSize().y(), probeMaxZ),
                    cleanProbe
                );
                discardEntities(
                    level,
                    probeMinX, -64, probeMinZ,
                    settings.probeSize().x(), settings.probeSize().y(), settings.probeSize().z()
                );
            }

            File file = new File(
                settings.outputDirectory(),
                "chunk_" + (jobIdCounter + 1) + ".npy"
            );
            if (capture == null) {
                LOGGER.warn("No capture was made; skipping file write");
                return 1;
            }
            short[] flat = new short[settings.captureSize().x() * settings.captureSize().y() * settings.captureSize().z()];
            int index = 0;

            for (int x = 0; x < settings.captureSize().x(); x++) {
                for (int y = 0; y < settings.captureSize().y(); y++) {
                    for (int z = 0; z < settings.captureSize().z(); z++) {
                        int id = capture[x][y][z];
                        if (id < 0 || id > Short.MAX_VALUE) {
                            throw new IOException("Block ID out of int16 range: " + id);
                        }
                        flat[index++] = (short) id;
                    }
                }
            }

            NpyFile.write(
                file.toPath(),
                flat,
                new int[] {settings.captureSize().x(), settings.captureSize().y(), settings.captureSize().z()},
                ByteOrder.LITTLE_ENDIAN
            );

            jobIdCounter++;
            source.sendSuccess(
                () -> Component.literal("Saved capture " + (jobIdCounter)),
                false
            );

            return 0;
        } catch (IOException e) {
            LOGGER.error("Failed to write the file", e);
            source.sendFailure(
                Component.literal("Could not write the file: " + e.getMessage())
            );
            return 1;
        } catch (Exception e) {
            LOGGER.error("An error occurred during dataset generation", e);
            source.sendFailure(
                Component.literal("An error occurred: " + e.getMessage())
            );
            return 1;
        }
    }

    public void generateDataset(
        CommandContext<CommandSourceStack> context
    ) throws CommandSyntaxException {
        if (candidates == null) {
            int width = chunkWidth();
            candidates = new int[Math.multiplyExact(width, width)];
            for (int i = 0; i < candidates.length; i++) {
                candidates[i] = i;
            }
        }
        while (jobIdCounter < settings.targetSamples() && nextCandidate < candidates.length) {
            tryOneSample(context);
        }
        if (jobIdCounter < settings.targetSamples()) {
            context.getSource().sendFailure(Component.literal(
                "No unused chunk positions remain. Saved " + jobIdCounter + " captures."
            ));
        }
    }

    private int chunkWidth() {
        return settings.chunkRange().maxExclusive() / 2 - settings.chunkRange().minInclusive() / 2;
    }

    public void saveBlockStateVocabulary(
    ) throws IOException {
        File blockStateToIdFile = new File(
            settings.outputDirectory(),
            "block_state_to_id_map.json"
        );
        File idToBlockStateFile = new File(
            settings.outputDirectory(),
            "id_to_block_state_map.json"
        );
        Files.createDirectories(settings.outputDirectory().toPath());

        Gson gson = new GsonBuilder().setPrettyPrinting().create();
        try (FileWriter writer = new FileWriter(blockStateToIdFile)) {
            gson.toJson(blockStateArrayMapper.getBlockStateToIdMap(), writer);
            System.out.println("JSON file saved successfully!");
        }

        try (FileWriter writer = new FileWriter(idToBlockStateFile)) {
            gson.toJson(blockStateArrayMapper.getIdToBlockStateMap(), writer);
            System.out.println("JSON file saved successfully!");
        }
    }

    public void resetJob(){
        jobIdCounter = 0;
        candidates = null;
        nextCandidate = 0;
    }

    public BlockStateArrayMapper getBlockStateArrayMapper() {
        return blockStateArrayMapper;
    }
}
