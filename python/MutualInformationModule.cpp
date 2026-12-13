/**
 * @file    MutualInformationModule.cpp
 *
 * fork: a Python module reading the mutual-information objective of Pandey et al. (AAAI 2012) of one scan and one
 * image at a LiDAR->camera pose, with the library's histogram of co-observed points, kernel density estimate (eq. 7)
 * and mutual information in nats (eqs. 1-4): what mi_cost_app reads, with the scan, the image and the pose passed in
 * memory instead of files, and without the crop box of the data loader or the optimiser.
 */

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <sensors_calib/sensors_calib.hpp>

namespace py = pybind11;

namespace
{
using PointCloudType = pcl::PointXYZI;
using PointCloud = pcl::PointCloud<PointCloudType>;
// no forcecast: an array numpy cannot cast safely, such as a float image, is a TypeError rather than truncated
using ByteArray = py::array_t<std::uint8_t, py::array::c_style>;
using DoubleArray = py::array_t<double, py::array::c_style>;
using RowMajorMatrix3d = Eigen::Matrix<double, 3, 3, Eigen::RowMajor>;
using RowMajorMatrix4d = Eigen::Matrix<double, 4, 4, Eigen::RowMajor>;

constexpr py::ssize_t ANY_EXTENT = -1;
constexpr py::ssize_t RGB_CHANNELS = 3;
constexpr py::ssize_t POINT_COORDINATES = 3;

void requireShape(const py::array& array, const std::vector<py::ssize_t>& shape, const std::string& name)
{
    bool matches = array.ndim() == static_cast<py::ssize_t>(shape.size());
    for (std::size_t i = 0; matches && i < shape.size(); ++i) {
        matches = shape[i] == ANY_EXTENT || array.shape(i) == shape[i];
    }

    if (!matches) {
        throw py::value_error(name + " has the wrong shape");
    }
}

cv::Mat grayImage(const ByteArray& rgb)
{
    requireShape(rgb, {ANY_EXTENT, ANY_EXTENT, RGB_CHANNELS}, "rgb");
    const cv::Mat colorImg(static_cast<int>(rgb.shape(0)), static_cast<int>(rgb.shape(1)), CV_8UC3,
                           const_cast<std::uint8_t*>(rgb.data()));

    // the library reads BGR through cv::imread and converts it with cv::COLOR_BGR2GRAY: the same grey values
    cv::Mat grayImg;
    cv::cvtColor(colorImg, grayImg, cv::COLOR_RGB2GRAY);
    return grayImg;
}

Eigen::Matrix3d intrinsics(const DoubleArray& K)
{
    requireShape(K, {3, 3}, "K");
    return Eigen::Map<const RowMajorMatrix3d>(K.data());
}

int histogramBins(const int numBins)
{
    if (numBins <= 0 || numBins > perception::MAX_BINS) {
        throw py::value_error("bins must lie in [1, 256]");
    }

    return numBins;
}
}  // namespace

namespace perception
{
/**
 *  @brief mutual information of laser reflectivity and the grey value of one image, over the points of a scan that are
 *  co-observed at a LiDAR->camera pose: in front of the camera and inside the image, at the nearest pixel
 */
class MutualInformation
{
 public:
    MutualInformation(const ByteArray& rgb, const DoubleArray& K, const int numBins)
        : m_grayImg(grayImage(rgb))
        , m_cameraInfo(intrinsics(K))
        , m_numBins(histogramBins(numBins))
    {
    }

    /**
     *  @return the mutual information in nats and the number of co-observed points it is estimated from
     */
    std::pair<double, int> operator()(const DoubleArray& points, const DoubleArray& reflectivity,
                                      const DoubleArray& pose) const
    {
        requireShape(points, {ANY_EXTENT, POINT_COORDINATES}, "points");
        requireShape(reflectivity, {points.shape(0)}, "reflectivity");
        requireShape(pose, {4, 4}, "pose");

        const auto xyz = points.unchecked<2>();
        const auto levels = reflectivity.unchecked<1>();
        PointCloud::Ptr cloud(new PointCloud);
        cloud->resize(points.shape(0));
        for (py::ssize_t i = 0; i < points.shape(0); ++i) {
            PointCloudType& point = (*cloud)[i];
            point.x = static_cast<float>(xyz(i, 0));
            point.y = static_cast<float>(xyz(i, 1));
            point.z = static_cast<float>(xyz(i, 2));
            point.intensity = static_cast<float>(levels(i));

            // the check CalibrationHandler makes of every scan it loads: the paper's reflectivity lies in [0, 255]
            if (!std::isfinite(point.intensity) || point.intensity < 0 || point.intensity > MAX_BINS - 1) {
                throw py::value_error("reflectivity outside [0, 255]");
            }
        }

        // what CalibrationHandler::calculateMICost computes for one scan, at a pose given as a matrix
        const Eigen::Affine3d affine(Eigen::Map<const RowMajorMatrix4d>(pose.data()));
        HistogramHandler::Ptr histogram(new HistogramHandler(m_numBins));
        histogram->update<PointCloudType>(m_grayImg, cloud, m_cameraInfo, affine);
        ProbabilityHandler probability(m_numBins);
        if (!probability.estimateKDE(histogram)) {
            throw py::value_error("fewer than two co-observed points");
        }

        return {probability.calculateMICost(false), histogram->totalPoints()};
    }

 private:
    cv::Mat m_grayImg;
    CameraInfo m_cameraInfo;
    int m_numBins;
};
}  // namespace perception

PYBIND11_MODULE(sensors_calib_mi, module)
{
    module.doc() = "Mutual information of laser reflectivity and image grey value (Pandey et al., AAAI 2012) at a pose";

    py::class_<perception::MutualInformation>(module, "MutualInformation")
        .def(py::init<const ByteArray&, const DoubleArray&, int>(), py::arg("rgb"), py::arg("k"), py::arg("bins"),
             "Grey value of an RGB image (H x W x 3, uint8), its intrinsics K (3 x 3) and the bins of each variable")
        .def("__call__", &perception::MutualInformation::operator(), py::arg("points"), py::arg("reflectivity"),
             py::arg("pose"),
             "Mutual information in nats and the number of co-observed points, for points (N x 3) of reflectivity in "
             "[0, 255] (N) at a cloud->camera pose (4 x 4)");
}
