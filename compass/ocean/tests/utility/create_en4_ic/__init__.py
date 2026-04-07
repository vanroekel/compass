from compass.ocean.tests.utility.create_en4_ic.create import Create
from compass.testcase import TestCase


class CreateEn4Ic(TestCase):
    """
    A test case for creating EN4-based temperature and salinity files for
    MPAS-Ocean initial conditions.
    """

    def __init__(self, test_group):
        """
        Create the test case

        Parameters
        ----------
        test_group : compass.ocean.tests.utility.Utility
            The test group that this test case belongs to
        """
        super().__init__(test_group=test_group, name='create_en4_ic')

        self.add_step(Create(test_case=self))
