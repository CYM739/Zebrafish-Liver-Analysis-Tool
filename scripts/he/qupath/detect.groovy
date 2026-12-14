// Run the paper's WatershedCellDetection on one image and export nucleus/cell instance labels.
// Usage: "QuPath-0.5.0 (console).exe" script -i <image> -a <pixel_um> -a <out_prefix> detect.groovy
import qupath.lib.images.servers.LabeledImageServer

def pixelUm = args[0] as double
def outPrefix = args[1]
def imageData = getCurrentImageData()
setImageType('BRIGHTFIELD_H_E')
setPixelSizeMicrons(pixelUm, pixelUm)
setColorDeconvolutionStains('{"Name" : "H&E default", "Stain 1" : "Hematoxylin", "Values 1" : "0.65 0.70 0.29", "Stain 2" : "Eosin", "Values 2" : "0.2159 0.8012 0.5581", "Background" : " 255 255 255"}')
clearAllObjects()
createFullImageAnnotation(true)
runPlugin('qupath.imagej.detect.cells.WatershedCellDetection', '''{
  "detectionImageBrightfield": "Hematoxylin OD", "requestedPixelSizeMicrons": 0.5,
  "backgroundRadiusMicrons": 8.0, "backgroundByReconstruction": true,
  "medianRadiusMicrons": 1.0, "sigmaMicrons": 1.5, "minAreaMicrons": 7.0, "maxAreaMicrons": 500.0,
  "threshold": 0.1, "maxBackground": 2.0, "watershedPostProcess": true,
  "cellExpansionMicrons": 2.0, "includeNuclei": true, "smoothBoundaries": true, "makeMeasurements": true}''')

def server = getCurrentServer()
for (nuc in [true, false]) {
    def b = new LabeledImageServer.Builder(imageData).backgroundLabel(0).useInstanceLabels().downsample(1.0).multichannelOutput(false)
    if (nuc) b = b.useCellNuclei() else b = b.useCells()
    writeImage(b.build(), outPrefix + (nuc ? '_nuclei.tif' : '_cells.tif'))
}
saveDetectionMeasurements(outPrefix + '_measurements.tsv')
println "cells: " + getCellObjects().size()
