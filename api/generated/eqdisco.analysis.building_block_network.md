> Co-occurrence network of the frequent building blocks. Nodes carry support and size;

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.analysis.building_block_network.html

# eqdisco.analysis.building_block_network

eqdisco.analysis.building_block_network(*models*, *min_support=0.1*, *min_lift=1.0*, *min_size=2*, *max_size=9*, *names=None*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/analysis/building_blocks.html#building_block_network)

Co-occurrence network of the frequent building blocks.

Nodes carry `support` and `size`; an edge links two blocks that occur in the same models more often than independence would predict (lift above `min_lift`), with attributes `count` and `lift`. Nested blocks (one contains the other) are not linked.

## Examples using `eqdisco.analysis.building_block_network`

!

[Building blocks and variable interactions](https://complexsystemsintelligence.github.io/eqdisco/auto_examples/09_analysis/plot_35_building_blocks.html)

Building blocks and variable interactions
