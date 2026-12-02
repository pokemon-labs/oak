from setuptools import setup, find_packages
from setuptools import Distribution


class BinaryDistribution(Distribution):
    def has_ext_modules(self):
        return True


def get_paths(directory):
    return [
        f"_native/{directory}/*.so",
        f"_bin/{directory}/search-test",
        f"_bin/{directory}/benchmark",
    ]


setup(
    name="oak-lab",
    version="1.2.0",
    packages=find_packages("src"),
    package_dir={"": "src"},
    include_package_data=True,
    package_data={
        "oak": get_paths("Release") + get_paths("Debug"),
    },
    distclass=BinaryDistribution,
)
