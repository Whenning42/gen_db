from dataclasses import dataclass

import numpy as np

from gen_db.distributions import Map, PowerLaw, Sample, Uniform
from gen_db.generation import Gen
from gen_db.generators import (
    CityNames,
    CompanyNames,
    PersonNames,
    PostalCodes,
    StreetAddresses,
)

NUM_CITIES = 3
NUM_COMPANIES = 10
NUM_PEOPLE = 20


def gen_cities(num_cities):
    city_gen = Gen(
        name=CityNames,
        population=PowerLaw(2, 10_000, 100_000),
        postal_code=PostalCodes(),
    )
    return city_gen.generate(num_cities)


def gen_companies(num_companies, cities):
    def get_revenue_fn(num_employees):
        N = num_employees.shape[0]
        return num_employees * np.random.randint(75, 200, N)

    num_employees = PowerLaw(2, 10, 10_000)
    company_gen = Gen(
        name=CompanyNames,
        street_address=StreetAddresses,
        num_employees=num_employees,
        revenue=Map(get_revenue_fn, num_employees),
    )
    return company_gen.generate(num_companies)


def gen_people(num_people, cities, companies):
    def get_employer(employer, is_employed):
        employer[is_employed == False] = -1  # noqa
        return employer

    is_employed = Sample([False, True], [0.3, 0.7])
    employer_dist = Sample(companies.id, companies.num_employees)
    people_gen = Gen(
        name=PersonNames,
        age=Uniform(np.arange(18, 99)),
        home_city=Sample(cities["id"], cities["population"]),
        employer=Map(get_employer, employer_dist, is_employed),
    )
    return people_gen.generate(num_people)


if __name__ == "__main__":
    cities = gen_cities(NUM_CITIES)
    companies = gen_companies(NUM_COMPANIES, cities)
    people = gen_people(NUM_PEOPLE, cities, companies)
    print(cities)
    print(companies)
    print(people)
