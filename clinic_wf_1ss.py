import math

import pandas as pd

from params import exam_type_prob

def get_exam_1ss(env, patient, clinic, rg, ai_on_dict, rad_change, rad_change_2,
                 recall_dx, accept_rate, i, site, *, planned_visit, planned_recall,
                 flag_recalled=1.0, flag_non_recalled=None):
    arrival_ts = env.now
    number = planned_visit.exam_draw
    probabilities = list(exam_type_prob(arrival_ts, site=site).values())
    pct_screen_mammo_after_ai_us_scheduled = probabilities[0]
    pct_dx_mammo_us_scheduled = sum(probabilities[:2])
    pct_dx_mammo_scheduled = sum(probabilities[:3])
    pct_dx_us_scheduled = sum(probabilities[:4])
    pct_us_guided_bx_scheduled = sum(probabilities[:5])
    pct_mammo_guided_bx_scheduled = sum(probabilities[:6])
    pct_screen_us_scheduled = sum(probabilities[:7])
    pct_mri_guided_bx_scheduled = sum(probabilities[:8])

    ai = ai_on_dict[math.floor(arrival_ts) + 7]
    will_attend = planned_visit.will_attend
    recall_yn = "Yes" if recall_dx else "No"

    # define timestamp logs
    got_checkin_staff_ts, release_checkin_staff_ts = pd.NA, pd.NA
    got_screen_us_machine_ts = pd.NA
    got_screen_scanner_ts, got_dx_scanner_ts, got_us_machine_ts, got_us_machine_after_dx_scanner_ts = pd.NA, pd.NA, pd.NA, pd.NA
    got_us_machine_bx_ts, got_scanner_after_us_bx_ts = pd.NA, pd.NA
    got_dx_scanner_before_us_ts, got_scanner_bx_ts = pd.NA, pd.NA
    got_scanner_after_mri_bx_ts = pd.NA
    got_mri_machine_ts = pd.NA
    got_dx_scanner_after_ai_ts, got_us_machine_after_dx_scanner_after_ai_ts, got_us_machine_after_ai_ts = pd.NA, pd.NA, pd.NA
    got_dx_scanner_before_us_after_ai_ts = pd.NA

    release_screen_us_machine_ts = pd.NA
    release_scanner_after_post_bx_mammo_ts = pd.NA
    release_dx_scanner_ts, release_us_machine_ts, release_dx_scanner_us_machine_ts, release_screen_scanner_ts = pd.NA, pd.NA, pd.NA, pd.NA
    release_us_machine_after_bx_ts = pd.NA
    release_dx_scanner_before_us_ts = pd.NA
    release_dx_scanner_us_machine_after_ai_ts, release_dx_scanner_after_ai_ts, release_us_machine_after_ai_ts = pd.NA, pd.NA, pd.NA
    release_dx_scanner_before_us_after_ai_ts = pd.NA
    begin_ai_assess_ts, end_ai_assess_ts = pd.NA, pd.NA
    release_mri_machine_ts = pd.NA

    got_public_wait_room_ts, release_public_wait_room_ts = pd.NA, pd.NA
    got_consent_staff_ts, release_consent_staff_ts = pd.NA, pd.NA
    got_change_room_ts, release_change_room_ts = pd.NA, pd.NA
    got_gowned_wait_room_ts, release_gowned_wait_room_ts = pd.NA, pd.NA
    got_checkout_change_room_ts, release_checkout_change_room_ts = pd.NA, pd.NA

    get_rad_dx_mammo_ts, release_rad_dx_mammo_ts = pd.NA, pd.NA
    get_rad_dx_us_ts, release_rad_dx_us_ts = pd.NA, pd.NA
    get_rad_dx_mammo_us_mammo_ts, release_rad_dx_mammo_us_mammo_ts = pd.NA, pd.NA
    get_rad_dx_mammo_us_us_ts, release_rad_dx_mammo_us_us_ts = pd.NA, pd.NA
    get_rad_ux_bx_ts, release_rad_us_bx_ts = pd.NA, pd.NA
    get_rad_mri_bx_ts, release_rad_mri_bx_ts = pd.NA, pd.NA
    get_rad_mammo_bx_ts, release_rad_mammo_bx_ts = pd.NA, pd.NA
    get_rad_dx_mammo_us_mammo_after_ai_ts, release_rad_dx_mammo_us_mammo_after_ai_ts = pd.NA, pd.NA
    get_rad_dx_mammo_us_us_after_ai_ts, release_rad_dx_mammo_us_us_after_ai_ts = pd.NA, pd.NA
    get_rad_dx_mammo_after_ai_ts, release_rad_dx_mammo_after_ai_ts = pd.NA, pd.NA
    get_rad_dx_us_after_ai_ts, release_rad_dx_us_after_ai_ts = pd.NA, pd.NA
    RSS, RSS_recall = pd.NA, pd.NA
    dx_in_days, dx_slot_num, dx_at_day = pd.NA, pd.NA, pd.NA
    refused = 'No'
    ai_flagged_for_recall = pd.NA
    ai_positive = pd.NA
    radiologist_agreed = pd.NA

    # determine no show
    if recall_dx:
        no_show = 'No' if will_attend else 'Yes'  # Attendance without the cancellation.
        patient_type = planned_visit.exam_type
    elif will_attend:
        no_show = 'No'

        # request a checkin staff
        with clinic.checkin_staff.request() as request:
            yield request
            got_checkin_staff_ts = env.now
            yield env.process(clinic.pt_checkin(patient))
            release_checkin_staff_ts = env.now

        # mri has own change rooms
        if number > pct_screen_us_scheduled:
            # 11. mri-guided bx
            if pct_screen_us_scheduled < number <= pct_mri_guided_bx_scheduled:
                patient_type = 'mri-guided bx'
                if not recall_dx:
                    with clinic.radiologist.request() as request_rad:
                        yield request_rad
                        got_mri_machine_ts = env.now
                        yield env.process(clinic.get_mri_guided_bx(patient))
                        release_mri_machine_ts = env.now

                    # post bx mammo
                    request = clinic.scanner.request()
                    yield request
                    got_scanner_after_mri_bx_ts = env.now
                    yield env.process(clinic.get_dx_mammo(patient))

                    # rad review
                    request_rad_2 = clinic.radiologist.request()
                    yield request_rad_2
                    get_rad_mri_bx_ts = env.now
                    yield env.process(clinic.rad_review(patient))
                    clinic.scanner.release(request)
                    clinic.radiologist.release(request_rad_2)
                    release_rad_mri_bx_ts = env.now
                    release_scanner_after_post_bx_mammo_ts = env.now

            # Other mri procedures
            if number > pct_mri_guided_bx_scheduled:
                patient_type = 'mri'

        else:
            # request a public wait room
            with clinic.public_wait_room.request() as request:
                yield request
                got_public_wait_room_ts = env.now
                yield env.process(clinic.use_public_wait_room(patient))
                release_public_wait_room_ts = env.now

            # request consent room (bx only)
            if number > pct_dx_us_scheduled:
                with clinic.consent_staff.request() as request:
                    yield request
                    got_consent_staff_ts = env.now
                    yield env.process(clinic.consent_patient(patient))
                    release_consent_staff_ts = env.now
            else:
                got_consent_staff_ts = pd.NA
                release_consent_staff_ts = pd.NA

            # request change room
            with clinic.change_room.request() as request:
                yield request
                got_change_room_ts = env.now
                yield env.process(clinic.use_change_room(patient))
                release_change_room_ts = env.now

            if site in ("Site_1", "Site_2", "Site_5") and clinic.gowned_wait_room is not None:
                # request gowned wait room
                with clinic.gowned_wait_room.request() as request:
                    yield request
                    got_gowned_wait_room_ts = env.now
                    yield env.process(clinic.use_gowned_wait_room((patient)))
                    release_gowned_wait_room_ts = env.now

            # 1-4. screen mammo w/ or w/o same-day dx
            if number <= pct_screen_mammo_after_ai_us_scheduled:

                RSS = planned_visit.rss
                RSS_recall = "Yes" if planned_visit.recalled else "No"
                patient_type = "screen"
                if ai:
                    flag_probability = flag_recalled if planned_visit.recalled else (flag_non_recalled or 0.0)
                    positive = planned_visit.ai_recall_draw < flag_probability
                    ai_positive = "Yes" if positive else "No"
                    if positive:
                        radiologist_agreed = "Yes" if planned_visit.recalled else "No"
                    ai_flagged_for_recall = "Yes" if positive and planned_visit.recalled else "No"
                if planned_recall is not None:
                    dx_at_day, dx_slot_num = planned_recall.day, planned_recall.slot
                    dx_in_days = dx_at_day - i
                    if ai and ai_flagged_for_recall == "Yes":
                        patient_type = f"screen + {planned_recall.visit.exam_type}"

                if not recall_dx:
                    # all screeners need screen mammo
                    with clinic.scanner.request() as request:
                        yield request
                        got_screen_scanner_ts = env.now
                        yield env.process(clinic.get_screen_mammo(patient))
                        release_screen_scanner_ts = env.now

                    if ai and (flag_non_recalled is None or ai_positive == "Yes"):
                        # In the two-rate model, only AI-positive screens use review time.
                        if rad_change:
                            request_rad_ai = clinic.radiologist_same_day.request()
                        else:
                            request_rad_ai = clinic.radiologist.request()
                        yield request_rad_ai
                        # print('1 - Same day rad doing review after screen mammo at', env.now)
                        begin_ai_assess_ts = env.now
                        yield env.process(clinic.get_ai_assess(patient))
                        end_ai_assess_ts = env.now
                        if rad_change:
                            clinic.radiologist_same_day.release(request_rad_ai)
                        else:
                            clinic.radiologist.release(request_rad_ai)
                        # print('1 - Same day rad finished doing review after screen mammo at', env.now)

                if patient_type == 'screen + dx mammo us' and ai:
                    # determine accept same-day dx or not
                    num_accept = rg.random()
                    if num_accept < accept_rate:
                        if not recall_dx:
                            request_2 = clinic.scanner.request()
                            yield request_2
                            got_dx_scanner_before_us_after_ai_ts = env.now
                            yield env.process(clinic.get_dx_mammo(patient))

                            # rad review
                            if rad_change:
                                request_rad_after_ai = clinic.radiologist_same_day.request()
                            else:
                                request_rad_after_ai = clinic.radiologist.request()
                            yield request_rad_after_ai
                            # print('2 - Same day rad doing review dx mammo after screen at', env.now)

                            get_rad_dx_mammo_us_mammo_after_ai_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request_2)
                            if rad_change:
                                clinic.radiologist_same_day.release(request_rad_after_ai)
                            else:
                                clinic.radiologist.release(request_rad_after_ai)
                            release_dx_scanner_before_us_after_ai_ts = env.now
                            release_rad_dx_mammo_us_mammo_after_ai_ts = env.now
                            # print('2 - Same day rad done doing review dx mammo after screen at ', env.now)

                            # dx us
                            request_3 = clinic.us_machine.request()
                            yield request_3
                            got_us_machine_after_dx_scanner_after_ai_ts = env.now
                            yield env.process(clinic.get_dx_us(patient))
                            # rad review
                            if rad_change:
                                request_rad_after_ai_2 = clinic.radiologist_same_day.request()
                            else:
                                request_rad_after_ai_2 = clinic.radiologist.request()
                            yield request_rad_after_ai_2
                            # print('2 - Same day rad doing review dx us after screen at', env.now)

                            get_rad_dx_mammo_us_us_after_ai_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request_3)
                            if rad_change:
                                clinic.radiologist_same_day.release(request_rad_after_ai_2)
                            else:
                                clinic.radiologist.release(request_rad_after_ai_2)
                            release_dx_scanner_us_machine_after_ai_ts = env.now
                            release_rad_dx_mammo_us_us_after_ai_ts = env.now
                            # print('2 - Same day rad done doing review dx us after screen at', env.now)
                    else:
                        patient_type = 'screen'
                        refused = 'Yes' # pt refused 1ss

                elif patient_type == 'screen + dx mammo' and ai:
                    # dx mammo

                    # determine accept same-day dx or not
                    num_accept = rg.random()
                    if num_accept < accept_rate:
                        if not recall_dx:
                            request_2 = clinic.scanner.request()
                            yield request_2
                            got_dx_scanner_after_ai_ts = env.now
                            yield env.process(clinic.get_dx_mammo(patient))

                            # rad review
                            if rad_change:
                                request_rad_after_ai = clinic.radiologist_same_day.request()
                            else:
                                request_rad_after_ai = clinic.radiologist.request()
                            yield request_rad_after_ai
                            # print('3 - Same day rad doing review for dx mammo after screen at', env.now)

                            get_rad_dx_mammo_after_ai_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request_2)
                            if rad_change:
                                clinic.radiologist_same_day.release(request_rad_after_ai)
                            else:
                                clinic.radiologist.release(request_rad_after_ai)
                            release_rad_dx_mammo_after_ai_ts = env.now
                            release_dx_scanner_after_ai_ts = env.now
                            # print('3 - Same day rad done doing review for dx mammo after screen at', env.now)
                    else:
                        patient_type = 'screen'
                        refused = 'Yes'

                elif patient_type == 'screen + dx us' and ai:
                    # determine accept same-day dx or not
                    num_accept = rg.random()
                    if num_accept < accept_rate:

                        if not recall_dx:
                            # dx us
                            request_2 = clinic.us_machine.request()
                            yield request_2
                            got_us_machine_after_ai_ts = env.now
                            yield env.process(clinic.get_dx_us(patient))

                            # rad review
                            if rad_change:
                                request_rad_after_ai = clinic.radiologist_same_day.request()
                            else:
                                request_rad_after_ai = clinic.radiologist.request()
                            yield request_rad_after_ai
                            # print('3 - Same day rad doing review for dx us after screen at', env.now)

                            get_rad_dx_us_after_ai_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request_2)
                            if rad_change:
                                clinic.radiologist_same_day.release(request_rad_after_ai)
                            else:
                                clinic.radiologist.release(request_rad_after_ai)
                            release_rad_dx_us_after_ai_ts = env.now
                            release_us_machine_after_ai_ts = env.now
                            # print('3 - Same day rad done doing review for dx us after screen at', env.now)
                    else:
                        patient_type = 'screen'
                        refused = 'Yes'

            # 5. dx mammo + dx us
            if pct_screen_mammo_after_ai_us_scheduled < number <= pct_dx_mammo_us_scheduled:
                patient_type = 'dx mammo us'

                if not recall_dx:
                    request = clinic.scanner.request()
                    yield request
                    got_dx_scanner_before_us_ts = env.now
                    yield env.process(clinic.get_dx_mammo(patient))

                    # rad review
                    if rad_change_2:
                        if clinic.radiologist_same_day.count != 0:  # count how many being used, if used then request radiologist
                            request_rad = clinic.radiologist.request()
                            yield request_rad
                            get_rad_dx_mammo_us_mammo_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request)
                            clinic.radiologist.release(request_rad)
                        else:
                            request_rad_2 = clinic.radiologist_same_day.request()
                            yield request_rad_2
                            # print('5 - Same day rad doing review for dx mammo at', env.now)
                            get_rad_dx_mammo_us_mammo_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request)
                            clinic.radiologist_same_day.release(request_rad_2)
                            # print('5 - Same day rad done doing review for dx mammo at', env.now)
                    else:
                        request_rad = clinic.radiologist.request()
                        yield request_rad
                        get_rad_dx_mammo_us_mammo_ts = env.now
                        yield env.process(clinic.rad_review(patient))
                        clinic.scanner.release(request)
                        clinic.radiologist.release(request_rad)
                    release_rad_dx_mammo_us_mammo_ts = env.now
                    release_dx_scanner_before_us_ts = env.now

                    # dx us
                    request_2 = clinic.us_machine.request()
                    yield request_2
                    got_us_machine_after_dx_scanner_ts = env.now
                    yield env.process(clinic.get_dx_us(patient))

                    # rad review
                    if rad_change_2:
                        if clinic.radiologist_same_day.count != 0:
                            request_rad_4 = clinic.radiologist.request()
                            yield request_rad_4
                            get_rad_dx_mammo_us_us_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request_2)
                            clinic.radiologist.release(request_rad_4)
                        else:
                            request_rad_3 = clinic.radiologist_same_day.request()
                            yield request_rad_3
                            # print('5 - Same day rad doing review for dx us at', env.now)
                            get_rad_dx_mammo_us_us_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request_2)
                            clinic.radiologist_same_day.release(request_rad_3)
                            # print('5 - Same day rad done doing review for dx us at', env.now)

                    else:
                        request_rad_4 = clinic.radiologist.request()
                        yield request_rad_4
                        get_rad_dx_mammo_us_us_ts = env.now
                        yield env.process(clinic.rad_review(patient))
                        clinic.us_machine.release(request_2)
                        clinic.radiologist.release(request_rad_4)
                    release_rad_dx_mammo_us_us_ts = env.now
                    release_dx_scanner_us_machine_ts = env.now

            # 6. dx mammo
            if pct_dx_mammo_us_scheduled < number <= pct_dx_mammo_scheduled:
                patient_type = 'dx mammo'

                if not recall_dx:
                    request = clinic.scanner.request()
                    yield request
                    got_dx_scanner_ts = env.now
                    yield env.process(clinic.get_dx_mammo(patient))
                    # rad review
                    if rad_change_2:
                        if clinic.radiologist_same_day.count != 0:
                            request_rad = clinic.radiologist.request()
                            yield request_rad
                            get_rad_dx_mammo_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request)
                            clinic.radiologist.release(request_rad)
                        else:
                            request_rad_2 = clinic.radiologist_same_day.request()
                            yield request_rad_2
                            # print('6 - Same day rad doing review for dx mammo at', env.now)
                            get_rad_dx_mammo_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request)
                            clinic.radiologist_same_day.release(request_rad_2)
                            # print('6 - Same day rad done doing review for dx mammo at', env.now)

                    else:
                        request_rad = clinic.radiologist.request()
                        yield request_rad
                        get_rad_dx_mammo_ts = env.now
                        yield env.process(clinic.rad_review(patient))
                        clinic.scanner.release(request)
                        clinic.radiologist.release(request_rad)
                    release_rad_dx_mammo_ts = env.now
                    release_dx_scanner_ts = env.now

            # 7. dx us
            if pct_dx_mammo_scheduled < number <= pct_dx_us_scheduled:
                patient_type = 'dx us'

                if not recall_dx:
                    request = clinic.us_machine.request()
                    yield request
                    got_us_machine_ts = env.now
                    yield env.process(clinic.get_dx_us(patient))

                    # rad review
                    if rad_change_2:
                        if clinic.radiologist_same_day.count != 0:
                            request_rad = clinic.radiologist.request()
                            yield request_rad
                            get_rad_dx_us_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request)
                            clinic.radiologist.release(request_rad)
                        else:
                            request_rad_2 = clinic.radiologist_same_day.request()
                            yield request_rad_2
                            # print('7 - Same day rad doing review for dx us at', env.now)
                            get_rad_dx_us_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.us_machine.release(request)
                            clinic.radiologist_same_day.release(request_rad_2)
                            # print('7 - Same day rad done doing review for dx us at', env.now)

                    else:
                        request_rad = clinic.radiologist.request()
                        yield request_rad
                        get_rad_dx_us_ts = env.now
                        yield env.process(clinic.rad_review(patient))
                        clinic.us_machine.release(request)
                        clinic.radiologist.release(request_rad)
                    release_rad_dx_us_ts = env.now
                    release_us_machine_ts = env.now

            # 8. us-guided bx
            if pct_dx_us_scheduled < number <= pct_us_guided_bx_scheduled:
                patient_type = 'us bx'

                if not recall_dx:
                    with clinic.us_machine.request() as request:
                        yield request
                        with clinic.radiologist.request() as request_rad:
                            yield request_rad
                            got_us_machine_bx_ts = env.now
                            got_scanner_bx_ts = pd.NA
                            yield env.process(clinic.get_us_guided_bx(patient))
                            release_us_machine_after_bx_ts = env.now

                    # post bx mammo
                    request_2 = clinic.scanner.request()
                    yield request_2
                    got_scanner_after_us_bx_ts = env.now
                    yield env.process(clinic.get_dx_mammo(patient))

                    # rad review
                    request_rad = clinic.radiologist.request()
                    get_rad_ux_bx_ts = env.now
                    yield request_rad
                    yield env.process(clinic.rad_review(patient))
                    clinic.scanner.release(request_2)
                    clinic.radiologist.release(request_rad)
                    release_rad_us_bx_ts = env.now
                    release_scanner_after_post_bx_mammo_ts = env.now

            # 9. mammo-guided bx
            if pct_us_guided_bx_scheduled < number <= pct_mammo_guided_bx_scheduled:
                patient_type = 'mammo bx'

                if not recall_dx:
                    with clinic.scanner.request() as request:
                        yield request
                        with clinic.radiologist.request() as request_rad:
                            yield request_rad
                            got_scanner_bx_ts = env.now
                            yield env.process(clinic.get_mammo_guided_bx(patient))
                            # post bx mammo
                            yield env.process(clinic.get_dx_mammo(patient))
                            # rad review
                            get_rad_mammo_bx_ts = env.now
                            yield env.process(clinic.rad_review(patient))
                            clinic.scanner.release(request)
                            clinic.radiologist.release(request_rad)
                            release_rad_mammo_bx_ts = env.now
                            release_scanner_after_post_bx_mammo_ts = env.now

            # 10. screen us
            if pct_mammo_guided_bx_scheduled < number <= pct_screen_us_scheduled:
                patient_type = 'screen us'

                if  not recall_dx:
                    with clinic.us_machine.request() as request:
                        yield request
                        got_screen_us_machine_ts = env.now
                        yield env.process(clinic.get_screen_us(patient))
                        release_screen_us_machine_ts = env.now

                # request a change room
                with clinic.change_room.request() as request:
                    yield request
                    got_checkout_change_room_ts = env.now
                    yield env.process(clinic.use_change_room(patient))
                    release_checkout_change_room_ts = env.now
    else:
        patient_type = ''
        no_show = 'Yes'

    exit_system_ts = env.now

    # create dict of timestamps
    timestamps = {'patient_id': patient,
                  'patient_type': patient_type,
                  'arrival_ts': arrival_ts,
                  'got_checkin_staff_ts': got_checkin_staff_ts,
                  'release_checkin_staff_ts': release_checkin_staff_ts,
                  'got_change_room_ts': got_change_room_ts,
                  'release_change_room_ts': release_change_room_ts,
                  'got_public_wait_room_ts': got_public_wait_room_ts,
                  'release_public_wait_room_ts': release_public_wait_room_ts,
                  'got_consent_staff_ts': got_consent_staff_ts,
                  'release_consent_staff_ts': release_consent_staff_ts,
                  'got_gowned_wait_room_ts': got_gowned_wait_room_ts,
                  'release_gowned_wait_room_ts': release_gowned_wait_room_ts,
                  'got_screen_scanner_ts': got_screen_scanner_ts,
                  'release_screen_scanner_ts': release_screen_scanner_ts,
                  'got_dx_scanner_after_ai_ts': got_dx_scanner_after_ai_ts,
                  'release_dx_scanner_after_ai_ts': release_dx_scanner_after_ai_ts,
                  'got_us_machine_after_ai_ts': got_us_machine_after_ai_ts,
                  'release_us_machine_after_ai_ts': release_us_machine_after_ai_ts,
                  'got_dx_scanner_before_us_after_ai_ts': got_dx_scanner_before_us_after_ai_ts,
                  'release_dx_scanner_before_us_after_ai_ts': release_dx_scanner_before_us_after_ai_ts,
                  'got_us_machine_after_dx_scanner_after_ai_ts': got_us_machine_after_dx_scanner_after_ai_ts,
                  'release_dx_scanner_us_machine_after_ai_ts': release_dx_scanner_us_machine_after_ai_ts,
                  'begin_ai_assess_ts': begin_ai_assess_ts,
                  'end_ai_assess_ts': end_ai_assess_ts,
                  'got_dx_scanner_ts': got_dx_scanner_ts,
                  'release_dx_scanner_ts': release_dx_scanner_ts,
                  'got_us_machine_ts': got_us_machine_ts,
                  'release_us_machine_ts': release_us_machine_ts,
                  'got_dx_scanner_before_us_ts': got_dx_scanner_before_us_ts,
                  'release_dx_scanner_before_us_ts': release_dx_scanner_before_us_ts,
                  'got_us_machine_after_dx_scanner_ts': got_us_machine_after_dx_scanner_ts,
                  'release_dx_scanner_us_machine_ts': release_dx_scanner_us_machine_ts,
                  'got_us_machine_bx_ts': got_us_machine_bx_ts,
                  'release_us_machine_after_bx_ts': release_us_machine_after_bx_ts,
                  'got_scanner_bx_ts': got_scanner_bx_ts,
                  'got_scanner_after_us_bx_ts': got_scanner_after_us_bx_ts,
                  'release_scanner_after_post_bx_mammo_ts': release_scanner_after_post_bx_mammo_ts,
                  'got_screen_us_machine_ts': got_screen_us_machine_ts,
                  'release_screen_us_machine_ts': release_screen_us_machine_ts,
                  'got_scanner_after_mri_bx_ts': got_scanner_after_mri_bx_ts,
                  'got_mri_machine_ts': got_mri_machine_ts,
                  'release_mri_machine_ts': release_mri_machine_ts,
                  'got_checkout_change_room_ts': got_checkout_change_room_ts,
                  'release_checkout_change_room_ts': release_checkout_change_room_ts,
                  'get_rad_dx_mammo_ts': get_rad_dx_mammo_ts,
                  'release_rad_dx_mammo_ts': release_rad_dx_mammo_ts,
                  'get_rad_dx_us_ts': get_rad_dx_us_ts,
                  'release_rad_dx_us_ts': release_rad_dx_us_ts,
                  'get_rad_dx_mammo_us_mammo_ts': get_rad_dx_mammo_us_mammo_ts,
                  'release_rad_dx_mammo_us_mammo_ts': release_rad_dx_mammo_us_mammo_ts,
                  'get_rad_dx_mammo_us_us_ts': get_rad_dx_mammo_us_us_ts,
                  'release_rad_dx_mammo_us_us_ts': release_rad_dx_mammo_us_us_ts,
                  'get_rad_ux_bx_ts': get_rad_ux_bx_ts,
                  'release_rad_us_bx_ts': release_rad_us_bx_ts,
                  'get_rad_mri_bx_ts': get_rad_mri_bx_ts,
                  'release_rad_mri_bx_ts': release_rad_mri_bx_ts,
                  'get_rad_mammo_bx_ts': get_rad_mammo_bx_ts,
                  'release_rad_mammo_bx_ts': release_rad_mammo_bx_ts,
                  'get_rad_dx_mammo_us_mammo_after_ai_ts': get_rad_dx_mammo_us_mammo_after_ai_ts,
                  'release_rad_dx_mammo_us_mammo_after_ai_ts': release_rad_dx_mammo_us_mammo_after_ai_ts,
                  'get_rad_dx_mammo_us_us_after_ai_ts': get_rad_dx_mammo_us_us_after_ai_ts,
                  'release_rad_dx_mammo_us_us_after_ai_ts': release_rad_dx_mammo_us_us_after_ai_ts,
                  'get_rad_dx_mammo_after_ai_ts': get_rad_dx_mammo_after_ai_ts,
                  'release_rad_dx_mammo_after_ai_ts': release_rad_dx_mammo_after_ai_ts,
                  'get_rad_dx_us_after_ai_ts': get_rad_dx_us_after_ai_ts,
                  'release_rad_dx_us_after_ai_ts': release_rad_dx_us_after_ai_ts,
                  'exit_system_ts': exit_system_ts,
                  'no_show': no_show,
                  'RSS': RSS,
                  'RSS_recall': RSS_recall,
                  'dx_in_days': dx_in_days,
                  'dx_slot_num': dx_slot_num,
                  'dx_at_day': dx_at_day,
                  'recall_yn': recall_yn,
                  'refused': refused
                  }
    timestamps["ai_positive"] = ai_positive
    timestamps["radiologist_agreed_with_ai"] = radiologist_agreed
    timestamps["ai_flagged_for_recall"] = ai_flagged_for_recall
    timestamps["scheduled_patient_type"] = planned_visit.exam_type
    timestamps["scheduled_no_show_rate"] = planned_visit.no_show_rate
    if planned_recall is not None:
        timestamps["dx_target_day"] = planned_recall.target_day
        timestamps["dx_scheduled_arrival_ts"] = planned_recall.visit.arrival
        timestamps["dx_scheduled_patient_type"] = planned_recall.visit.exam_type
        timestamps["dx_scheduled_no_show"] = (
            "No" if planned_recall.visit.will_attend else "Yes"
        )
    else:
        timestamps["dx_target_day"] = pd.NA
        timestamps["dx_scheduled_arrival_ts"] = pd.NA
        timestamps["dx_scheduled_patient_type"] = pd.NA
        timestamps["dx_scheduled_no_show"] = pd.NA
    clinic.timestamps_list.append(timestamps)

