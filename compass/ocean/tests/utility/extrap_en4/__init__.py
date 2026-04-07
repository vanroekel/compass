from compass.ocean.tests.utility.create_en4_ic.create import Create
from compass.ocean.tests.utility.extrap_en4.extrap_step import ExtrapStep
from compass.ocean.tests.utility.extrap_en4.remap_topography import (
    RemapTopography,
)
from compass.testcase import TestCase


class ExtrapEn4(TestCase):
    """
    A test case for creating EN4 source files, remapping topography to the
    EN4 grid and extrapolating EN4 data into cavities, grounded ice and land.
    """

    def __init__(self, test_group):
        """
        Create the test case

        Parameters
        ----------
        test_group : compass.ocean.tests.utility.Utility
            The test group that this test case belongs to
        """
        super().__init__(test_group=test_group, name='extrap_en4')

        self.add_step(Create(test_case=self))
        self.add_step(RemapTopography(test_case=self))
        self.add_step(ExtrapStep(test_case=self))
