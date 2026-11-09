package name.modid;

import net.fabricmc.api.ModInitializer;
import net.fabricmc.fabric.api.command.v2.CommandRegistrationCallback;
import net.minecraft.commands.CommandSourceStack;
import net.minecraft.commands.Commands;
import net.minecraft.core.BlockPos;
import net.minecraft.resources.Identifier;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.entity.Entity;
import net.minecraft.world.entity.Mob;
import net.minecraft.world.entity.item.ItemEntity;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;
import net.minecraft.world.level.block.state.properties.BlockStateProperties;
import net.minecraft.world.phys.AABB;
import net.minecraft.core.registries.BuiltInRegistries;
import net.minecraft.network.chat.Component;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.Dictionary;
import java.util.HashMap;
import java.util.Map;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import com.google.gson.JsonElement;
import com.mojang.brigadier.CommandDispatcher;
import com.mojang.brigadier.arguments.StringArgumentType;
import com.mojang.brigadier.context.CommandContext;
import com.mojang.brigadier.exceptions.CommandSyntaxException;
import com.mojang.serialization.Codec;
import com.mojang.serialization.DataResult;
import com.mojang.serialization.JsonOps;

public class VillageDatasetGenerator implements ModInitializer {
	public static final String MOD_ID = "village-dataset-generator";

	// This logger is used to write text to the console and the log file.
	// It is considered best practice to use your mod id as the logger's name.
	// That way, it's clear which mod wrote info, warnings, and errors.
	public static final Logger LOGGER = LoggerFactory.getLogger(MOD_ID);

	private static Map<String, Integer> blockVocabulary = Map.of(
		"minecraft:air", 0,
		"minecraft:stone", 1,
		"minecraft:dirt", 2
	);

	private static Codec<int[][][]> intArray3DCodec = Codec.INT.listOf().listOf().listOf().xmap(
		list -> {
			return list.stream()
				.map(list2D -> list2D.stream()
					.map(list1D -> list1D.toArray(new Integer[0]))
					.toArray(int[][]::new))
				.toArray(int[][][]::new);
		},
		array -> Arrays.stream(array)
			.map(array2D -> Arrays.stream(array2D)
				.map(array1D -> Arrays.stream(array1D)
					.boxed()
					.toList())
				.toList())
			.toList()
	);

	private static void clearLeftovers(
			ServerLevel level, int minX, int minY, int minZ,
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

	private static int generateVillageDataset(CommandContext<CommandSourceStack> context) throws CommandSyntaxException{
		CommandSourceStack source = context.getSource();
		CommandDispatcher<CommandSourceStack> dispatcher = source.dispatcher();
		String outputPath = StringArgumentType.getString(context, "output_path");

		int minX = -32;
		int minY = -64;
		int minZ = -32;
		int sizeX = 64;
		int sizeY = 64;
		int sizeZ = 64;

		BlockState[][][] savedChunk = new BlockState[sizeX][sizeY][sizeZ];
		for (int x = 0; x < sizeX; x++) {
			for (int y = 0; y < sizeY; y++) {
				for (int z = 0; z < sizeZ; z++) {
					BlockState state = source.getLevel().getBlockState(
						new BlockPos(minX + x, minY + y, minZ + z)
					);
					savedChunk[x][y][z] = state;
				}
			}
		}

		for (int i = 0; i < 10; i++) {
			int i_ = i;
			dispatcher.execute("place structure minecraft:village_plains 0 64 0", source);
			int[][][] generatedChunk = new int[sizeX][sizeY][sizeZ];
			for (int x = 0; x < sizeX; x++) {
				for (int y = 0; y < sizeY; y++) {
					for (int z = 0; z < sizeZ; z++) {
						BlockPos pos = new BlockPos(minX + x, minY + y, minZ + z);
						BlockState state = source.getLevel().getBlockState(pos);
						Block block = state.getBlock();
						String id = BuiltInRegistries.BLOCK
							.getKey(block)
							.toString();
						generatedChunk[x][y][z] = blockVocabulary.getOrDefault(id, -1);
						source.getLevel().setBlock(pos, savedChunk[x][y][z], Block.UPDATE_CLIENTS);
					}
				}
			}

			clearLeftovers(source.getLevel(), minX, minY, minZ, sizeX, sizeY, sizeZ);

			DataResult<JsonElement> serializeResult = intArray3DCodec.encodeStart(JsonOps.INSTANCE, generatedChunk);
			JsonElement jsonElement = serializeResult.getOrThrow(error -> new RuntimeException("Failed to serialize generated chunk: " + error));

			
			try {
				Path outputDir = Paths.get(outputPath);
				Files.createDirectories(outputDir);
				Path outputFilePath = outputDir.resolve("chunk_" + (i_ + 1) + ".json");
				Files.writeString(outputFilePath, jsonElement.toString(), StandardCharsets.UTF_8);
			} catch (IOException e) {
				// TODO Auto-generated catch block
				e.printStackTrace();
			}

			

			source.sendSuccess(() -> Component.literal("Saved capture " + (i_ + 1)), false);
		}
		
		return 0;
	}

	@Override
	public void onInitialize() {
		// This code runs as soon as Minecraft is in a mod-load-ready state.
		// However, some things (like resources) may still be uninitialized.
		// Proceed with mild caution.

		CommandRegistrationCallback.EVENT.register((dispatcher, registryAccess, environment) -> {
			dispatcher.register(Commands.literal("generate")
				.then(Commands.argument("output_path", StringArgumentType.string())
				.executes(VillageDatasetGenerator::generateVillageDataset))
				
			);
		});

		LOGGER.info("Hello Fabric world!");
	}



	public static Identifier id(String path) {
		return Identifier.fromNamespaceAndPath(MOD_ID, path);
	}
}
