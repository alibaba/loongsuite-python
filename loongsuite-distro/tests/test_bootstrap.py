# Copyright The OpenTelemetry Authors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

from loongsuite.distro.bootstrap import filter_packages


def _write_wheel(directory, name, version):
    """Write a wheel that holds only the metadata that bootstrap reads."""
    distribution = name.replace("-", "_")
    wheel = directory / f"{distribution}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as whl_zip:
        whl_zip.writestr(
            f"{distribution}-{version}.dist-info/METADATA",
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n",
        )
    return wheel


class TestAutoDetectDeerFlow(unittest.TestCase):
    """--auto-detect installs DeerFlow only with a supported DeerFlow."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.wheel = _write_wheel(
            Path(directory.name),
            "loongsuite-instrumentation-deerflow",
            "0.10.0.dev0",
        )

    def _auto_detect(self, installed_versions):
        with mock.patch(
            "loongsuite.distro.bootstrap.get_installed_package_version",
            side_effect=installed_versions.get,
        ):
            _, instrumentations = filter_packages(
                [self.wheel], auto_detect=True
            )
        return instrumentations

    def test_skips_deerflow_without_a_supported_deerflow(self):
        for installed_versions in ({}, {"deerflow-harness": "3.0.0"}):
            with self.subTest(installed_versions=installed_versions):
                self.assertEqual(self._auto_detect(installed_versions), [])

    def test_installs_deerflow_with_a_supported_deerflow(self):
        # DeerFlow is installed from its repository, whose main branch has
        # a development version.
        for version in ("2.0.0", "2.3.0.dev0"):
            with self.subTest(version=version):
                self.assertEqual(
                    self._auto_detect({"deerflow-harness": version}),
                    [self.wheel],
                )


if __name__ == "__main__":
    unittest.main()
