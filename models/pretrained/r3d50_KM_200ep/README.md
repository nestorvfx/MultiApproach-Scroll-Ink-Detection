# `r3d50_KM_200ep.pth`: the encoder start of D and D1 (not included)

ResNet3D-50 pretrained on Kinetics-700 + Moments in Time by Hara, Kataoka & Satoh (MIT License, Copyright (c) 2017
Kensho Hara): the initialisation the official PHerc. 1667 ink models also start from. D and D1 load it into their
encoder (conv1's RGB weights summed into one channel) with a fresh decoder; it is needed only to train them again
(`--r3d-init`, [`../../../training/README.md`](../../../training/README.md) §4–5).

**Not included here.** Download it from the authors' release, https://github.com/kenshohara/3D-ResNets-PyTorch (the
pretrained models listed in its README), and check it against the file D and D1 were trained from:

| | |
|---|---|
| File | `r3d50_KM_200ep.pth` |
| sha256 | `6e723bedd6f7801d00a574ee468b9bde4b54bc411ab4c975a2318d8f01f8cef2` (`SHA256SUMS` here: `sha256sum -c SHA256SUMS` in the folder of the download) |
| Licence | MIT; the notice is in `../../D_ink9um_all1-r3d50/LICENSE` and `code/THIRD_PARTY_NOTICES.md` |
