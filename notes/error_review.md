# Error review (unseen cameras)

Model: DINOv2 ViT-S/14 frozen + logistic regression (C=0.001, balanced), threshold 0.193 frozen on val.
Sheet: `results/accepted_errors_unseen.png` (made by `error_sheet.py`, not committed because it shows dataset images; the rows are in `results/accepted_errors_unseen.csv`) = the 12 most confident *accepted* mistakes on `test`, max 2 per camera, i.e. the errors the review policy lets through.

## What the confident mistakes look like

| camera | label | predicted | conf | what's in the frame |
| --- | --- | --- | --- | --- |
| 288 | loxodonta africana | aepyceros melampus | 0.94 | an impala right in front, elephants far back. both are there, the label only names one |
| 288 | aepyceros melampus | loxodonta africana | 0.90 | small impala + two elephants at the waterhole, same problem the other way round |
| 287 | bos taurus | giraffa camelopardalis | 0.94 | a giraffe, no cattle visible. label is per image but probably copied from the burst / sequence, or just wrong |
| 58 | cephalophus nigrifrons | cricetomys gambianus | 0.84, 0.82 | night IR, the animal is a few pixels at the right edge. at 224px it is basically gone |
| 289 | leopardus pardalis | panthera onca | 0.81, 0.74 | ocelot clearly visible, called jaguar. real fine-grained confusion (spotted cat, similar habitat) |
| 301, 270, 101 | crax rubra <-> meleagris ocellata | | 0.68-0.81 | big dark ground birds, often low light. curassow vs ocellated turkey |

So the *most confident* errors are mostly not background shortcuts: 4/12 are label problems (two species in one frame, or a frame without the labelled animal), the rest are tiny animals or similar-looking species. The background shows up elsewhere (below).

## Confusions overall (test, all errors)

Top pairs: meleagris ocellata -> leptotila plumbeiceps (281 of 1589), aepyceros melampus -> madoqua guentheri (263 of 1929), loxodonta africana -> aepyceros melampus (130 of 727), crax rubra -> leptotila plumbeiceps (95 of 806). Mostly within the same region's species (the Central American birds with each other, the Kenyan antelopes with each other), which is also what you'd expect if the model partly recognises *the kind of place*.

## Cameras

Accuracy per unseen camera ranges from 0 to 1 (median 0.83). Camera 288 alone is 2,636 of the 9,789 test images (27%), so test numbers lean on it heavily; that's why the CIs in the README resample cameras, not images. At camera 101 more than half of the *accepted* predictions are wrong (selective risk 0.55) - one global threshold does not protect individual cameras.

## Empty frames

The probe has no "empty" class, so it has to name a species for a frame with no animal. On both familiar and unseen cameras ~85% of empty frames clear the review threshold (median confidence 0.27-0.28 vs ~0.55 for animals; the threshold is 0.19). Most empty frames are called madoqua guentheri (dik-dik), a small animal that is often hard to see, i.e. the probe's "nothing much here" class. On unseen cameras the empty-frame prediction matches the class the probe predicts most often for real animals at that camera 58% of the time (shuffled-camera null 21%) - the camera's look pushes towards a camera-specific answer.

If this were deployed on raw camera-trap output, an empty/animal detector (e.g. MegaDetector) would have to run first; the species probe alone would put most empty frames through as confident species.
