// Dump WatershedCellDetection intermediate stages (same ImageJ/QuPath calls as v0.5.0) for one image.
// Usage: "QuPath-0.5.0 (console).exe" script -i <image> -a <pixel_um> -a <out_prefix> stages.groovy
import ij.IJ
import ij.ImagePlus
import ij.gui.Wand
import ij.plugin.filter.EDM
import ij.plugin.filter.RankFilters
import ij.process.*
import qupath.imagej.processing.*
import qupath.imagej.tools.IJTools
import qupath.lib.regions.RegionRequest

def pixelUm = args[0] as double
def out = args[1]
setImageType('BRIGHTFIELD_H_E')
setPixelSizeMicrons(pixelUm, pixelUm)
setColorDeconvolutionStains('{"Name" : "H&E default", "Stain 1" : "Hematoxylin", "Values 1" : "0.65 0.70 0.29", "Stain 2" : "Eosin", "Values 2" : "0.2159 0.8012 0.5581", "Background" : " 255 255 255"}')
def imageData = getCurrentImageData()
def server = getCurrentServer()
double ds = 0.5 / pixelUm
def pathImage = IJTools.convertToImagePlus(server, RegionRequest.createInstance(server.getPath(), ds, 0, 0, server.getWidth(), server.getHeight()))
def cp = pathImage.getImage().getProcessor()
IJ.saveAsTiff(new ImagePlus("rgb", cp), out + "_rgb.tif")
def fps = IJTools.colorDeconvolve((ColorProcessor) cp, imageData.getColorDeconvolutionStains())
def fpDet = fps[0]
def save = { ImageProcessor ip, String n -> IJ.saveAsTiff(new ImagePlus(n, ip.convertToFloatProcessor()), out + "_" + n + ".tif") }
save(fpDet, "H")
double px = 1 / 0.5
double bgR = 8 * px, medR = 1 * px, sigma = 1.5 * px, thr = 0.1, maxBg = 2.0
def fpLoG = fpDet.duplicate()
def rf = new RankFilters()
rf.rank(fpLoG, medR, RankFilters.MEDIAN)
save(fpLoG, "median")
def ipBg = fpLoG.duplicate()
rf.rank(ipBg, bgR, RankFilters.MIN)
ByteProcessor bpMask = null
int w = fpLoG.getWidth(), h = fpLoG.getHeight()
for (int i = 0; i < w * h; i++) if (ipBg.getf(i) > maxBg) { if (bpMask == null) bpMask = new ByteProcessor(w, h); bpMask.setf(i, 1f) }
if (bpMask != null) { rf.rank(bpMask, bgR * 2, RankFilters.MAX); for (int i = 0; i < w * h; i++) if (bpMask.getf(i) != 0f) ipBg.setf(i, Float.NEGATIVE_INFINITY) }
MorphologicalReconstruction.morphologicalReconstruction(ipBg, fpLoG)
save(ipBg, "bg")
fpLoG.copyBits(ipBg, 0, 0, Blitter.SUBTRACT)
def ipToMeasure = fpLoG.duplicate()
save(ipToMeasure, "sub")
fpLoG.blurGaussian(sigma)
fpLoG.convolve([0, -1, 0, -1, 4, -1, 0, -1, 0] as float[], 3, 3)
save(fpLoG, "log")
def bpLoG = SimpleThresholding.thresholdAbove(fpLoG, 0f)
def ipTemp = MorphologicalReconstruction.findRegionalMaxima(fpLoG, 0.001f, false)
def ipLabels = RoiLabeling.labelImage(ipTemp, 0, false)
save(ipLabels.duplicate(), "maxima")
Watershed.doWatershed(fpLoG, ipLabels, 0, false)
save(ipLabels, "wslabels")
ipLabels.setThreshold(0.5, Double.POSITIVE_INFINITY, ImageProcessor.NO_LUT_UPDATE)
def rois = RoiLabeling.getFilledPolygonROIs(ipLabels, Wand.FOUR_CONNECTED)
def bp = new ByteProcessor(w, h)
bp.setValue(255)
for (r in rois) {
    ipToMeasure.setRoi(r); double mean = ipToMeasure.getStatistics().mean
    if (mean <= thr) continue
    if (bpMask != null) { bpMask.setRoi(r); if (bpMask.getStatistics().mean > 0) continue }
    bp.fill(r)
}
ipToMeasure.resetRoi()
save(bp, "keep")
bp.setThreshold(127, Double.POSITIVE_INFINITY, ImageProcessor.NO_LUT_UPDATE)
bp.filter(ImageProcessor.MAX)
bp.copyBits(bpLoG, 0, 0, Blitter.AND)
def rois2 = RoiLabeling.getFilledPolygonROIs(bp, Wand.FOUR_CONNECTED)
bp.setValue(255)
for (r in rois2) bp.fill(r)
save(bp, "merged")
new EDM().toWatershed(bp)
save(bp, "split")
def fpB = fpDet.duplicate()
fpB.blurGaussian(1)
fpB.convolve([0, -1, 0, -1, 4, -1, 0, -1, 0] as float[], 3, 3)
def bp2 = SimpleThresholding.thresholdAbove(fpB, 0f)
bp2.copyBits(bp, 0, 0, Blitter.MIN)
bp.filter(ByteProcessor.MIN)
bp.copyBits(bp2, 0, 0, Blitter.MAX)
save(bp, "refined")
println "ok " + w + "x" + h
