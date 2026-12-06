"""Native Java block-state registry used by geometry, foliage and the world writer."""
names=['air','smooth_stone','stone','polished_andesite','andesite','light_gray_concrete','gray_concrete','white_concrete','light_gray_terracotta','cyan_terracotta','gray_terracotta','deepslate_tiles','polished_deepslate','stone_bricks','bricks','red_terracotta','brown_terracotta','yellow_terracotta','green_terracotta','cyan_concrete','blue_terracotta','black_concrete','iron_block','spruce_planks','oak_planks','dark_oak_planks','gray_stained_glass','light_gray_stained_glass','sea_lantern','cut_sandstone','sandstone','white_terracotta','smooth_quartz','green_concrete','red_concrete','blue_concrete','yellow_concrete','oxidized_copper','polished_blackstone','black_terracotta','brown_concrete','mossy_stone_bricks','copper_block','chain[axis=y,waterlogged=false]']
dirs=('north','east','south','west')
def bar(mask):
    return 'iron_bars['+','.join(k+'='+str(bool(mask&(1<<dirs.index(k)))).lower() for k in sorted(dirs))+',waterlogged=false]'
names += [bar(m) for m in range(16)]
names += ['ladder[facing='+d+',waterlogged=false]' for d in dirs]
ids={s:i for i,s in enumerate(names)}

def sid(name):
    if name not in ids:
        ids[name]=len(names);names.append(name)
    return ids[name]
