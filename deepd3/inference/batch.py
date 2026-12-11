import os
import argparse
import flammkuchen as fl
import numpy as np
import tifffile
from deepd3.core.analysis import Stack, ROI2D_Creator, ROI3D_Creator

parser = argparse.ArgumentParser()
parser.add_argument('stack', type=str, help='File to be segmented')
parser.add_argument('neuralnetwork', metavar='nn', type=str, help='Deep neural network for spine and dendrite segmentation')
parser.add_argument('--xy', type=float, help='Pixel size in xy in microns (default: 0.094)', default=0.094)
parser.add_argument('--z', type=float, help='Plane spacing in z in microns (default: 0.5)', default=0.5)
parser.add_argument('--output_dir', type=str, help='Folder for outputs (default: next to the stack)', default=None)
parser.add_argument('--save_tiff', action='store_true', help='Also save probabilities and ROI label map as TIFFs for Fiji (default: False)', default=False)
parser.add_argument('--tile_size', metavar='ts', type=int, help='Tile size for segmentation (default: 128)', default=128)
parser.add_argument('--inset_size', metavar='is', type=int, help='Inset size for segmentation (default: 96)', default=96)
parser.add_argument('--average', action='store_const', const=True, help='Predict segmentation with four offsets, average. (default: False)', default=False)
parser.add_argument('--plane', action='store_const', const=True, help='Predict segmentation in a whole plane at once. (default: False)', default=False)
parser.add_argument('--clean_dendrite', action='store_const', const=True, help='Clean dendrite using connected components per plane (2D). (default: False)', default=False)
parser.add_argument('--clean_dendrite_3d', action=argparse.BooleanOptionalAction, help='Clean dendrite using connected components in three dimensions (3D). (default: True)', default=True)
parser.add_argument('--min_dendrite_size',  type=int, help='Minimum dendrite element size in px for cleaning (default: 100)', default=100)
parser.add_argument('--dendrite_threshold',  type=float, help='Dendrite probability threshold for cleaning (default: 0.7)', default=0.7)
parser.add_argument('--dendrite_dilation',  type=int, help='Dendrite dilation iterations for spine cleaning (default: 11)', default=11)
parser.add_argument('--clean_spines',  action=argparse.BooleanOptionalAction, help='Clean spines using dendrite prediction dilation. (default: True)', default=True)


parser.add_argument('--build_rois_2d', action='store_const', const=True, help='Enable 2D ROI building')
parser.add_argument('--build_rois_3d', action='store_const', const=True, help='Enable 3D ROI building')

parser.add_argument('--roi_method',  type=str, help='ROI building method: floodfill or connected components (default: floodfill)', default="floodfill")
parser.add_argument('--roi_areaThreshold',  type=float, help='ROI probability threshold for area (default: 0.25)', default=0.25)
parser.add_argument('--roi_peakThreshold',  type=float, help='ROI probability threshold for peak (default: 0.80)', default=0.80)
parser.add_argument('--roi_seedDelta',  type=float, help='Pixel similarity to seed pixel (default: 0.2)', default=0.2)
parser.add_argument('--roi_distanceToSeed',  type=float, help='Distance to seed pixel in microns, using --xy/--z (default: 10)', default=10)

parser.add_argument('--watershed',  action='store_const', const=True, help='Apply watershed (default: False)', default=False)
parser.add_argument('--clean_rois', action='store_const', const=True, help='Enable ROI cleaning (2D ROIs only)')
parser.add_argument('--max_dendrite_displacement', type=float, help='Maximum distance of a 2D ROI to the dendrite in px, for --clean_rois (default: 30)', default=30)
parser.add_argument('--min_roi_size', type=int, help='Minimum ROI size in px (default: 10)', default=10)
parser.add_argument('--max_roi_size', type=int, help='Maximum ROI size in px (default: 1000)', default=1000)
parser.add_argument('--min_planes', type=int, help='Minimum Planes an ROI should span (default: 1)', default=1)

if __name__ == '__main__':
    args = parser.parse_args()

    dimensions = dict(xy=args.xy, z=args.z)

    # Define filenames
    fn = args.stack
    base = os.path.splitext(os.path.basename(fn))[0]
    out_dir = args.output_dir if args.output_dir else os.path.dirname(fn)
    os.makedirs(out_dir or ".", exist_ok=True)
    pred_fn = os.path.join(out_dir, base+".prediction")
    rois_fn = os.path.join(out_dir, base+".rois")


    print("Loading stack...")
    S = Stack(fn, dimensions=dimensions)
    print(f"Stack shape {S.stack.shape}, voxel size xy={args.xy} um, z={args.z} um")

    if args.average:
        print("Predicting inset four times, average")
        S.predictFourFold(args.neuralnetwork,
                args.tile_size,
                args.inset_size)

    elif args.plane:
        print("Predict whole image in plane")
        S.predictWholeImage(args.neuralnetwork)

    else:
        print("Predicting inset")
        S.predictInset(args.neuralnetwork,
                    args.tile_size,
                    args.inset_size)


    if args.clean_dendrite:
        print("Cleaning dendrite in 2D")
        d = S.cleanDendrite(args.dendrite_threshold, args.min_dendrite_size)
        S.prediction[..., 0] = d
        S.prediction[..., 2] = d

    if args.clean_dendrite_3d:
        print("Cleaning dendrite in 3D")
        d = S.cleanDendrite3D(args.dendrite_threshold, args.min_dendrite_size)
        S.prediction[..., 0] = d
        S.prediction[..., 2] = d

    if args.clean_spines:
        print("Cleaning spines")
        s = S.cleanSpines(args.dendrite_threshold, args.dendrite_dilation)
        S.prediction[..., 1] = s

    print("Saving predictions")
    fl.save(pred_fn,
            dict(dendrites=S.prediction[...,0].astype(np.float32),
                spines=S.prediction[..., 1].astype(np.float32)),
                compression='blosc')

    if args.save_tiff:
        for i, name in ((0, "dendrites"), (1, "spines")):
            tifffile.imwrite(os.path.join(out_dir, f"{base}_{name}.tif"),
                             (S.prediction[..., i] * 255).round().astype(np.uint8),
                             imagej=True, metadata=dict(axes='ZYX'))


    roi_map = None

    if args.build_rois_2d:
        print("Building 2D ROIs...")

        if args.build_rois_3d:
            print("********************")
            print("Caution: You also selected 3D ROI building, ", end="")
            print("please disable then 2D ROI building.")
            print("No 3D ROIs will be built.")
            print("********************")

        r = ROI2D_Creator(S.prediction[..., 0],
            S.prediction[..., 1],
            args.roi_areaThreshold)

        r.create(args.watershed)

        if args.clean_rois:
            print("Cleaning 2D ROIs...")
            r.clean(args.max_dendrite_displacement,
                    args.min_roi_size,
                    args.dendrite_threshold)

        print("Saving 2D ROIs...")
        fl.save(rois_fn,
                dict(rois=r.rois, roi_map=r.roi_map),
                compression='blosc')
        roi_map = r.roi_map

    elif args.build_rois_3d:
        print("Building 3D ROIs...")
        r = ROI3D_Creator(S.prediction[..., 0],
            S.prediction[..., 1],
            args.roi_method,
            args.roi_areaThreshold,
            args.roi_peakThreshold,
            args.roi_seedDelta,
            args.roi_distanceToSeed,
            dimensions)

        n_rois = r.create(args.min_roi_size,
            args.max_roi_size,
            args.min_planes,
            args.watershed)
        print(f"{n_rois} 3D ROIs retained")

        print("Saving ROIs...")
        fl.save(rois_fn,
                dict(rois=r.rois, roi_map=r.roi_map),
                compression='blosc')
        roi_map = r.roi_map

    if args.save_tiff and roi_map is not None:
        # ImageJ cannot read int32; uint16 holds up to 65535 labels
        dtype = np.uint16 if roi_map.max() <= np.iinfo(np.uint16).max else np.float32
        tifffile.imwrite(os.path.join(out_dir, f"{base}_rois.tif"),
                         roi_map.astype(dtype),
                         imagej=True, metadata=dict(axes='ZYX'))

    print("Done!")


