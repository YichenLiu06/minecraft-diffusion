package com.villagedataset;

import com.sk89q.worldedit.EditSession;
import com.sk89q.worldedit.WorldEdit;
import com.sk89q.worldedit.WorldEditException;
import com.sk89q.worldedit.extent.clipboard.BlockArrayClipboard;
import com.sk89q.worldedit.fabric.FabricAdapter;
import com.sk89q.worldedit.function.operation.ForwardExtentCopy;
import com.sk89q.worldedit.function.operation.Operation;
import com.sk89q.worldedit.function.operation.Operations;
import com.sk89q.worldedit.math.BlockVector3;
import com.sk89q.worldedit.session.ClipboardHolder;
import com.sk89q.worldedit.world.World;

import net.minecraft.server.level.ServerLevel;

public class SchematicUtils {
    public static BlockArrayClipboard copyRegion(ServerLevel level, BlockArrayClipboard clipboard) throws WorldEditException{

		World world = FabricAdapter.adapt(level);
		ForwardExtentCopy forwardExtentCopy = new ForwardExtentCopy(
			world, clipboard.getRegion(), clipboard, clipboard.getOrigin()
		);
        forwardExtentCopy.setCopyingEntities(false);
		// configure here
		Operations.complete(forwardExtentCopy);
		return clipboard;
	}

	public static void pasteRegion(ServerLevel level, BlockArrayClipboard clipboard, BlockVector3 targetMin) throws WorldEditException{
		World world = FabricAdapter.adapt(level);
		try (EditSession editSession = WorldEdit.getInstance().newEditSession(world)) {
			Operation operation = new ClipboardHolder(clipboard)
					.createPaste(editSession)
					.to(targetMin)
					// configure here
					.build();
			Operations.complete(operation);
		}
	}
}
