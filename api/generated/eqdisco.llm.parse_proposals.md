> Parse an answer into expressions; constants c0, c1,... become parameters (start value 1). Lines that do not parse, use unknown symbols or exceed max_size nodes are skipped silently.

Source: https://complexsystemsintelligence.github.io/eqdisco/api/generated/eqdisco.llm.parse_proposals.html

# eqdisco.llm.parse_proposals

eqdisco.llm.parse_proposals(*text*, *feature_names*, *max_size=60*)[[source]](https://complexsystemsintelligence.github.io/eqdisco/_modules/eqdisco/llm.html#parse_proposals)

Parse an answer into expressions; constants `c0,c1,...` become parameters (start value 1).

Lines that do not parse, use unknown symbols or exceed `max_size` nodes are skipped silently.
