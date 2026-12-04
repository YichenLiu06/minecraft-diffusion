package com.villagedataset;

import java.util.HashMap;
import java.util.Map;

import com.mojang.brigadier.exceptions.CommandSyntaxException;
import net.minecraft.commands.arguments.blocks.BlockStateParser;
import net.minecraft.core.BlockPos;
import net.minecraft.core.registries.Registries;
import net.minecraft.server.level.ServerLevel;
import net.minecraft.world.level.block.Block;
import net.minecraft.world.level.block.state.BlockState;

public class BlockStateArrayMapper {

    private Map<String, Integer> blockStateToIdMap = new HashMap<>();
    private Map<Integer, String> idToBlockStateMap = new HashMap<>();

    Integer[][][] copyBlockStateArray(ServerLevel level, BlockPos minInclusive, BlockPos maxExclusive) {
        int sizeX = maxExclusive.getX() - minInclusive.getX();
        int sizeY = maxExclusive.getY() - minInclusive.getY();
        int sizeZ = maxExclusive.getZ() - minInclusive.getZ();

        Integer[][][] blockStates = new Integer[sizeX][sizeY][sizeZ];

        for (int x = minInclusive.getX(); x < maxExclusive.getX(); x++) {
            for (int y = minInclusive.getY(); y < maxExclusive.getY(); y++) {
                for (int z = minInclusive.getZ(); z < maxExclusive.getZ(); z++) {
                    BlockPos pos = new BlockPos(x, y, z);
                    BlockState blockState = level.getBlockState(pos);
                    String blockStateString = BlockStateParser.serialize(blockState);
                    if (!blockStateToIdMap.containsKey(blockStateString)) {
                        int newId = blockStateToIdMap.size();
                        blockStateToIdMap.put(blockStateString, newId);
                        idToBlockStateMap.put(newId, blockStateString);
                    }
                    blockStates[x - minInclusive.getX()][y - minInclusive.getY()][z - minInclusive.getZ()] = blockStateToIdMap.get(blockStateString);
                }
            }
        }

        return blockStates;
    }

    void pasteBlockStateArray(
        ServerLevel level, 
        BlockPos minInclusive, 
        BlockPos maxExclusive, 
        Integer[][][] blockStates
    ) {
        int sizeX = maxExclusive.getX() - minInclusive.getX();
        int sizeY = maxExclusive.getY() - minInclusive.getY();
        int sizeZ = maxExclusive.getZ() - minInclusive.getZ();

        for (int x = minInclusive.getX(); x < maxExclusive.getX(); x++) {
            for (int y = minInclusive.getY(); y < maxExclusive.getY(); y++) {
                for (int z = minInclusive.getZ(); z < maxExclusive.getZ(); z++) {
                    BlockPos pos = new BlockPos(x, y, z);
                    Integer blockStateId = blockStates[x - minInclusive.getX()][y - minInclusive.getY()][z - minInclusive.getZ()];
                    if (idToBlockStateMap.containsKey(blockStateId)) {
                        String blockStateString = idToBlockStateMap.get(blockStateId);
                        try {
                            BlockState blockState = BlockStateParser.parseForBlock(
                                level.registryAccess().lookupOrThrow(Registries.BLOCK),
                                blockStateString,
                                false
                            ).blockState();
                            level.setBlock(pos, blockState, Block.UPDATE_ALL);
                        } catch (CommandSyntaxException e) {
                            throw new IllegalArgumentException("Invalid block state: " + blockStateString, e);
                        }
                    }
                }
            }
        }
    }

    boolean isBlockStateArrayEqual(Integer[][][] array1, Integer[][][] array2) {
        if (array1.length != array2.length) return false;
        if (array1[0].length != array2[0].length) return false;
        if (array1[0][0].length != array2[0][0].length) return false;

        for (int x = 0; x < array1.length; x++) {
            for (int y = 0; y < array1[0].length; y++) {
                for (int z = 0; z < array1[0][0].length; z++) {
                    if (!array1[x][y][z].equals(array2[x][y][z])) {
                        return false;
                    }
                }
            }
        }

        return true;
    }

    Map<String, Integer> getBlockStateToIdMap() {
        return Map.copyOf(blockStateToIdMap);
    }
    
    Map<Integer, String> getIdToBlockStateMap() {
        return Map.copyOf(idToBlockStateMap);
    }

    void resetMaps() {
        blockStateToIdMap.clear();
        idToBlockStateMap.clear();
    }
}
