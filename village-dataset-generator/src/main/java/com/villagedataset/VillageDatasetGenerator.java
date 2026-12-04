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

    private static final GenerationSettings settings = new GenerationSettings(
        new File("/mnt/c/Users/yiche/Downloads/village_dataset"),
        500,
        new Dimensions(OUTPUT_SIZE_X, OUTPUT_SIZE_Y, OUTPUT_SIZE_Z),
        new Dimensions(PROBE_SIZE_X, PROBE_SIZE_Y, PROBE_SIZE_Z),
        20,
        new Range(
            -CHUNK_RANGE, CHUNK_RANGE
        )
    );
    private static final GenerationJob generationJob = new GenerationJob(settings);

    private static int generateVillageDataset(
            CommandContext<CommandSourceStack> context
    ) throws CommandSyntaxException {
        generationJob.generateDataset(context);
        try{
            generationJob.saveBlockStateVocabulary();
        } catch (IOException e) {
            throw new RuntimeException(e);
        }
        return 1;
    }

    private static int resetJob(
            CommandContext<CommandSourceStack> context
    ) throws CommandSyntaxException {
        generationJob.resetJob();
        return 1;
    }

    @Override
    public void onInitialize() {
        CommandRegistrationCallback.EVENT.register(
            (dispatcher, registryAccess, environment) -> {
                dispatcher.register(
                    Commands.literal("generate")
                    .executes(
                        VillageDatasetGenerator::generateVillageDataset
                    )
                );
            }
        );

        CommandRegistrationCallback.EVENT.register(
            (dispatcher, registryAccess, environment) -> {
                dispatcher.register(
                    Commands.literal("reset_job")
                    .executes(
                        VillageDatasetGenerator::resetJob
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