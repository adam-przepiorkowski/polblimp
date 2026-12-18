# negative_concord

In Polish, negative concord items such as *nikt*, *nic*, *żaden*,
*nigdy* and *nigdzie* typically require sentential negation
expressed by the negative particle *nie*.

Three transformation options were implemented to generate ungrammatical
sentences:

- **Replace:** replace the negative particle *nie* with *tak*.
- **Drop:** remove the negative particle *nie*.
- **Move:** move the negative particle *nie* to another
  position in the sentence,

The transformations are deterministic. By default, the generator
uses the displacement transformation.

## Examples

### Replace 'nie'

```
Nikt nie przeczytał książki.
*Nikt tu przeczytał książki.
```

### Drop 'nie'

```
Nikt nie przeczytał książki.
*Nikt przeczytał książki.
```

### Move 'nie'

```
Nikt nie przeczytał książki.
*Nikt przeczytał nie książki.
```
## Query

```
a-node $pred := [
  tag in {'VERB', 'ADJ'},
  deprel = 'root',

  child a-node $neg := [
    deprel in {'advmod:neg', 'advmod'}
  ],

  child a-node $negc := [
    lemma in {'nikt', 'nic', 'żaden', 'nigdy', 'nigdzie'}
  ]
];
```

## Moving 'nie'

The first suitable dependent of the root is selected as the new
position for the negative particle. If the selected dependent has
an attached preposition, the particle is placed before the
preposition.

Negative concord items and dependents with the relations `conj`,
`csubj` and `ccomp` are excluded as target positions.

If no suitable dependent is found, the particle is relocated using
a fallback based on its original position in the sentence.

Capitalization is adjusted after the transformation.

## Note

The API is not used in this implementation. Instead, the query logic is adapted to Python in a matching function that identifies relevant sentences locally.