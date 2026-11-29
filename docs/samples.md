# Recorded samples

All text below is model output, not edited. Generated with
`artifacts/checkpoints/model.pt` on an M-series GPU.

## 1. `Lily was a little girl who` — temperature 0.75, top-k 40

```text
Lily was a little girl who loved to play outside and explore. She had made the pet to make spoons to the bottom.
One day, Lily's dad came over and asked her what she was doing. "Lily, can you help me come back?" he asked.
Her dad smiled and nodded. "You're welcome, Lily," her dad said.
```

## 2. `One day, a little boy named Ben found a` — temperature 0.65, top-k 40

```text
One day, a little boy named Ben found a big tree. He was three years old and he was scared. He asked his mom if he could touch it.
Ben told his mom that he might be sad and kind. He told them to be careful and come to the tree. They told him he was very curious. They told the tree to be careful with the trees.
```

## 3. `The little robot` — temperature 0.7, top-k 40

```text
The little robot started to try the robot and was able to go in.
The family had a surprise for the robot. They both had a lot of fun with the family. They felt scared and happy. They thanked the moral of the story is
```

Note what is still wrong: sentence-level meaning drifts (Lily's dad asks *her* for help,
then thanks her for it), and rare words sometimes get invented. The grammar holds up;
the long-range plot does not. That is the ceiling of 27M tokens of training, not of
the architecture.