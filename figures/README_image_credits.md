# Photo credits for the README figures

The [forklift load-state dataset release](https://github.com/hmitm/forklift-load-state/releases/tag/datasets-v1.0) provides the photographs, labels and GLIP-T boxes used here. Loaded and empty are dataset labels.

The [input comparison](Forklift_README_4plus4.jpg) shows the full image (Raw), the Default Detector (DD) crop using the selected GLIP-T box without an added margin, and the expanded crop (Exp). We extended the box by half its width on each side and half its height above and below, clipped it to the frame, resized each view to 448 × 448 and scaled the layout for display.

The [masking comparison](readme_masking.png) uses B0239 and B0042. Each row shows the same expanded crop with only the box interior visible, only the surrounding area visible, and both regions visible. We applied the masks before resizing each view to 224 × 224.

## Dataset A

The sources list [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The figure uses the following training and validation images.

- [inoueak, forklift-person v2](https://universe.roboflow.com/inoueak/forklift-person/dataset/2) · A0141 (train)
- [Pedro Gabriel, forklift v1](https://universe.roboflow.com/pedro-gabriel/forklift-nq17r/dataset/1) · A0582 (train), A0616 (train), A0218 (validation)


## Dataset B

The release lists the following photographs from the external evaluation set as public domain. See the [DVIDS use notice](https://www.dvidshub.net/about/copyright) for conditions and third-party rights.

- [B0414](https://www.dvidshub.net/image/9811064/lcf-24-supply-stage) · Photo by Cpl. Daniel Garcia, 24th Marine Expeditionary Unit, via DVIDS
- [B0098](https://www.dvidshub.net/image/8031632/87th-aps-port-dawg-challenge-incorporates-sports) · Photo by Master Sgt. Patrick O'Reilly, 445th Airlift Wing, Wright-Patterson AFB, Ohio, via DVIDS
- [B0239](https://www.dvidshub.net/image/2343764/marines-and-sailors-receive-supplies-and-mail-christmas-day) · Photo by Sgt. Austin Long, 26th Marine Expeditionary Unit, via DVIDS
- [B0042](https://www.dvidshub.net/image/3271515/170328-n-tv230-007) · Photo by Bill M Sanders, U.S. Navy, via DVIDS

The appearance of U.S. Department of War (DoW) visual information does not imply or constitute DoW endorsement.
